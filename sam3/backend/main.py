"""
FastAPI backend for real-time RC car detection using SAM3
Processes video frames and returns bounding boxes via WebSocket
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import base64
import json
import asyncio
from typing import Optional
from pathlib import Path
import os
from io import BytesIO
from dotenv import load_dotenv
from PIL import Image
import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

app = FastAPI(title="SAM3 RC Car Detection API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global SAM3 client
sam3_model: Optional[object] = None
sam3_processor: Optional[Sam3Processor] = None


class ConnectionManager:
    """Manages WebSocket connections"""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
    
    async def send_json(self, websocket: WebSocket, data: dict) -> bool:
        try:
            await websocket.send_json(data)
            return True
        except (WebSocketDisconnect, RuntimeError):
            self.disconnect(websocket)
            return False


manager = ConnectionManager()


def initialize_sam3():
    """Initialize the local SAM3 model and processor."""
    global sam3_model, sam3_processor
    if sam3_model is None or sam3_processor is None:
        print("🚀 Initializing SAM3 model...")
        checkpoint_path = Path(
            os.getenv(
                "SAM3_CHECKPOINT_PATH",
                BASE_DIR.parent / "models" / "sam3.1" / "sam3.1.pt",
            )
        ).expanduser()
        if not checkpoint_path.exists():
            raise RuntimeError(
                "Local SAM3 checkpoint not found. Set SAM3_CHECKPOINT_PATH in .env to a local facebook/sam3.1 checkpoint file."
            )

        device = os.getenv("SAM3_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"📦 Loading local SAM3 checkpoint from: {checkpoint_path}")
        print(f"🖥️ Using device: {device}")

        sam3_model = build_sam3_image_model(
            checkpoint_path=str(checkpoint_path),
            version="sam3.1",
            device=device,
        )
        sam3_processor = Sam3Processor(sam3_model)
        print("✅ SAM3 model loaded successfully!")
    return sam3_model, sam3_processor


def extract_bounding_boxes(results: dict, prompt: str) -> list[dict]:
    """
    Extract bounding boxes from SAM3 post-processed results
    
    Args:
        results: SAM3 post-processed result dictionary
        prompt: Detection label
        
    Returns:
        List of bounding box dictionaries with coordinates
    """
    try:
        boxes = results.get("boxes")
        scores = results.get("scores")

        if boxes is None:
            return []

        if hasattr(boxes, "detach"):
            boxes = boxes.detach().cpu().tolist()
        if hasattr(scores, "detach"):
            scores = scores.detach().cpu().tolist()

        scores = scores or []
        
        bboxes = []
        for i, box in enumerate(boxes):
            if len(box) != 4:
                continue

            x1, y1, x2, y2 = box
            x = int(round(x1))
            y = int(round(y1))
            width = int(round(x2 - x1))
            height = int(round(y2 - y1))

            # Filter out very small detections
            if width > 10 and height > 10:
                bboxes.append({
                    "id": i,
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                    "confidence": float(scores[i]) if i < len(scores) else 0.0,
                    "label": prompt,
                })
        
        return bboxes
    except Exception as e:
        print(f"❌ Error extracting bounding boxes: {e}")
        return []


def detect_in_frame(frame_data: bytes, prompt: str) -> dict:
    """
    Detect objects in a single frame using SAM3
    
    Args:
        frame_data: Raw frame image data
        prompt: Text prompt for detection
        
    Returns:
        Detection results with bounding boxes
    """
    _, processor = initialize_sam3()

    try:
        image = Image.open(BytesIO(frame_data)).convert("RGB")
        inference_state = processor.set_image(image)
        results = processor.set_text_prompt(state=inference_state, prompt=prompt)

        bboxes = extract_bounding_boxes(results, prompt)

        return {
            "success": True,
            "bboxes": bboxes,
            "count": len(bboxes)
        }

    except Exception as e:
        print(f"❌ Detection error: {e}")
        return {
            "success": False,
            "error": str(e),
            "bboxes": [],
            "count": 0
        }


async def process_video_stream(video_path: str, prompt: str, websocket: WebSocket):
    """
    Process video file and stream detections via WebSocket
    
    Args:
        video_path: Path to uploaded video
        prompt: Detection prompt
        websocket: WebSocket connection
    """
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    try:
        sent = await manager.send_json(websocket, {
            "type": "info",
            "fps": fps,
            "total_frames": total_frames,
            "message": "Starting video processing..."
        })
        if not sent:
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Encode frame as JPEG
            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            # Detect objects in frame
            detection_result = detect_in_frame(frame_bytes, prompt)
            
            # Stop quickly on quota/network failures to avoid noisy repeated errors.
            if not detection_result["success"]:
                error_text = detection_result.get("error", "")
                fatal_error = (
                    "ZeroGPU quota" in error_text
                    or "Temporary failure in name resolution" in error_text
                    or "handshake operation timed out" in error_text
                )
                if fatal_error:
                    await manager.send_json(websocket, {
                        "type": "error",
                        "message": f"Detection stopped: {error_text}"
                    })
                    break

            # Encode frame as base64 for sending to frontend
            frame_b64 = base64.b64encode(frame_bytes).decode('utf-8')
            
            # Send detection results
            sent = await manager.send_json(websocket, {
                "type": "detection",
                "frame_number": frame_count,
                "total_frames": total_frames,
                "progress": round((frame_count / total_frames) * 100, 2) if total_frames > 0 else 0,
                "frame": frame_b64,
                "bboxes": detection_result["bboxes"],
                "count": detection_result["count"]
            })
            if not sent:
                break
            
            # Small delay to prevent overwhelming the client
            await asyncio.sleep(0.01)
        
        # Send completion message
        await manager.send_json(websocket, {
            "type": "complete",
            "message": "Video processing complete!",
            "total_frames_processed": frame_count
        })
        
    except Exception as e:
        await manager.send_json(websocket, {
            "type": "error",
            "message": str(e)
        })
    finally:
        cap.release()


@app.on_event("startup")
async def startup_event():
    """Initialize SAM3 model on startup"""
    initialize_sam3()


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "SAM3 RC Car Detection API",
        "endpoints": {
            "websocket": "/ws/detect",
            "upload": "/upload"
        }
    }


@app.post("/upload")
async def upload_video(
    video: UploadFile = File(...),
    prompt: str = Form(default="RC car")
):
    """
    Upload video for processing
    Returns a session ID for WebSocket connection
    """
    try:
        # Save uploaded video
        video_dir = Path("uploads")
        video_dir.mkdir(exist_ok=True)
        
        video_path = video_dir / f"{video.filename}"
        with open(video_path, "wb") as f:
            content = await video.read()
            f.write(content)
        
        return JSONResponse({
            "success": True,
            "video_path": str(video_path),
            "prompt": prompt,
            "message": "Video uploaded successfully. Connect to WebSocket to start processing."
        })
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )


@app.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    """
    WebSocket endpoint for real-time detection streaming
    
    Expected message format:
    {
        "action": "start",
        "video_path": "path/to/video.mp4",
        "prompt": "RC car"
    }
    """
    await manager.connect(websocket)
    
    try:
        sent = await manager.send_json(websocket, {
            "type": "connected",
            "message": "WebSocket connected successfully"
        })
        if not sent:
            return
        
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message = json.loads(data)
            
            action = message.get("action")
            
            if action == "start":
                video_path = message.get("video_path")
                prompt = message.get("prompt", "RC car")
                
                if not video_path or not os.path.exists(video_path):
                    await manager.send_json(websocket, {
                        "type": "error",
                        "message": "Invalid video path"
                    })
                    continue
                
                # Process video and stream results
                await process_video_stream(video_path, prompt, websocket)
            
            elif action == "ping":
                sent = await manager.send_json(websocket, {
                    "type": "pong"
                })
                if not sent:
                    return
            
            else:
                await manager.send_json(websocket, {
                    "type": "error",
                    "message": f"Unknown action: {action}"
                })
    
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        print("Client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
        await manager.send_json(websocket, {
            "type": "error",
            "message": str(e)
        })
        manager.disconnect(websocket)


@app.post("/detect/frame")
async def detect_frame(
    frame: UploadFile = File(...),
    prompt: str = Form(default="RC car")
):
    """
    Single frame detection endpoint (non-streaming)
    """
    try:
        # Read frame data
        frame_data = await frame.read()
        
        # Detect objects
        result = detect_in_frame(frame_data, prompt)
        
        return JSONResponse(result)
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

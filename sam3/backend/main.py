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
import tempfile
import os
from dotenv import load_dotenv
from gradio_client import Client, handle_file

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
sam3_client: Optional[Client] = None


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
    """Initialize the SAM3 model client"""
    global sam3_client
    if sam3_client is None:
        print("🚀 Initializing SAM3 model...")
        hf_token = (
            os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACEHUB_API_TOKEN")
            or os.getenv("HUGGING_FACE_HUB_TOKEN")
        )

        if hf_token:
            sam3_client = Client("hasanbasbunar/SAM3", hf_token=hf_token)
            print("🔐 Using Hugging Face token authentication")
        else:
            sam3_client = Client("hasanbasbunar/SAM3")
            print("⚠️ No Hugging Face token found; using anonymous access")
        print("✅ SAM3 model loaded successfully!")
    return sam3_client


def extract_bounding_boxes(image_path: str, mask_path: str) -> list[dict]:
    """
    Extract bounding boxes from segmentation mask
    
    Args:
        image_path: Original image path
        mask_path: Segmentation mask path
        
    Returns:
        List of bounding box dictionaries with coordinates
    """
    try:
        # Read the mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return []
        
        # Find contours in the mask
        contours, _ = cv2.findContours(
            mask, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        bboxes = []
        for i, contour in enumerate(contours):
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter out very small detections
            if w > 10 and h > 10:
                bboxes.append({
                    "id": i,
                    "x": int(x),
                    "y": int(y),
                    "width": int(w),
                    "height": int(h),
                    "confidence": 1.0,  # SAM3 doesn't provide confidence scores
                    "label": "RC car"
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
    client = initialize_sam3()
    frame_path = None
    retry_frame_path = None
    mask_path = None

    try:
        # Save frame to temporary file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_frame:
            tmp_frame.write(frame_data)
            frame_path = tmp_frame.name

        # HF Space contract:
        # predict(image, text_prompt, threshold, mask_threshold, api_name="/process_image_text")
        # Use handle_file to ensure the input is uploaded in the format expected by Gradio.
        try:
            response = client.predict(
                image=handle_file(frame_path),
                text_prompt=prompt,
                threshold=0.5,
                mask_threshold=0.5,
                api_name="/process_image_text"
            )
        except Exception as first_error:
            # Retry once with a downscaled frame to reduce upstream OOM/processing failures.
            print(f"⚠️ Primary SAM3 call failed, retrying with smaller frame: {first_error}")

            img = cv2.imdecode(np.frombuffer(frame_data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise first_error

            h, w = img.shape[:2]
            max_side = max(h, w)
            if max_side > 1024:
                scale = 1024.0 / float(max_side)
                new_w = max(1, int(w * scale))
                new_h = max(1, int(h * scale))
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as retry_tmp:
                retry_frame_path = retry_tmp.name
            cv2.imwrite(retry_frame_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

            response = client.predict(
                image=handle_file(retry_frame_path),
                text_prompt=prompt,
                threshold=0.5,
                mask_threshold=0.5,
                api_name="/process_image_text"
            )

        print("✅ SAM3 call succeeded using endpoint: /process_image_text")

        # Gradio returns (result, details) for this endpoint.
        result_image = response[0] if isinstance(response, (list, tuple)) and response else response

        if isinstance(result_image, dict):
            mask_path = result_image.get("path")
        elif isinstance(result_image, str):
            mask_path = result_image

        # Extract bounding boxes from result
        bboxes = []
        if mask_path and os.path.exists(mask_path):
            bboxes = extract_bounding_boxes(frame_path, mask_path)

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
    finally:
        if mask_path and os.path.exists(mask_path):
            try:
                os.unlink(mask_path)
            except Exception:
                pass
        if frame_path and os.path.exists(frame_path):
            try:
                os.unlink(frame_path)
            except Exception:
                pass
        if retry_frame_path and os.path.exists(retry_frame_path):
            try:
                os.unlink(retry_frame_path)
            except Exception:
                pass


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

import cv2
import numpy as np
import base64
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
import face_recognition
import uvicorn
import os

app = FastAPI()

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize YOLO Model

# Initialize YOLO Model
# Using YOLO-World for open-vocabulary detection (support for watch, glasses)
try:
    model = YOLO("yolov8s-world.pt")  # or yolov8s-worldv2.pt
    # Define custom classes we want to detect
    custom_classes = ["person", "chair", "cell phone", "watch", "glasses"]
    model.set_classes(custom_classes)
except Exception as e:
    print(f"Failed to load YOLO-World, falling back to standard YOLOv8n: {e}")
    model = YOLO("yolov8n.pt")
    # Fallback mapping
    # 0: person, 56: chair, 67: cell phone
    # we can't detect watch/glasses easily in fallback
    custom_classes = None

# Global stores
person_tracking = {} # {track_id: start_sitting_time}
person_is_sitting = {} # {track_id: bool}

def check_intersection(box1, box2):
    # box: [x1, y1, x2, y2]
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return False
    return True

@app.get("/")
async def get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    frame_count = 0
    try:
        while True:
            data = await websocket.receive_text()
            if "data:image" in data:
                header, encoded = data.split(",", 1)
                img_bytes = base64.b64decode(encoded)
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame is not None:
                    # Run YOLO tracking
                    # persist=True maintains ID across frames
                    # If customized classes, IDs correspond to index in custom_classes
                    results = model.track(frame, persist=True, verbose=False)
                    
                    annotated_frame = frame.copy()
                    
                    # Extract boxes for chairs and persons
                    chairs = []
                    persons = [] # list of (box, id)
                    
                    if results[0].boxes.id is not None:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        cls = results[0].boxes.cls.cpu().numpy()
                        ids = results[0].boxes.id.cpu().numpy()
                        
                        for box, class_id, track_id in zip(boxes, cls, ids):
                            x1, y1, x2, y2 = map(int, box)
                            
                            # Determine Label
                            if custom_classes:
                                # YOLO World IDs are indices in our list
                                label = custom_classes[int(class_id)]
                            else:
                                # Standard COCO
                                label = model.names[int(class_id)]
                                
                            # Visualization Color
                            color = (0, 255, 0)
                            if label == "person":
                                persons.append((box, track_id))
                                color = (255, 0, 0)
                            elif label == "chair":
                                chairs.append(box)
                                color = (0, 0, 255)
                            elif label == "cell phone":
                                color = (255, 255, 0)
                            elif label == "watch":
                                color = (255, 165, 0)
                            elif label == "glasses":
                                color = (0, 255, 255)

                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(annotated_frame, f"{label} {int(track_id) if track_id is not None else ''}", 
                                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # Logic: Check if person overlaps with chair
                    for p_box, p_id in persons:
                        is_sitting = False
                        for c_box in chairs:
                            if check_intersection(p_box, c_box):
                                is_sitting = True
                                break
                        
                        if is_sitting:
                            if p_id not in person_tracking:
                                person_tracking[p_id] = time.time()
                            
                            duration = time.time() - person_tracking[p_id]
                            # Display Duration
                            cx = int(p_box[0])
                            cy = int(p_box[1]) + 20
                            cv2.putText(annotated_frame, f"Sitting: {int(duration)}s", (cx, cy), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        else:
                            # Reset if standing (optional, or just pause)
                            if p_id in person_tracking:
                                del person_tracking[p_id]

                    # Face Recognition (Heavy, run every 5 frames)
                    if frame_count % 5 == 0:
                        # Detect faces
                        # Using face_recognition library on the small frame is okay-ish on CPU
                        # Convert to RGB
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        face_locations = face_recognition.face_locations(rgb_frame)
                        
                        for (top, right, bottom, left) in face_locations:
                            cv2.rectangle(annotated_frame, (left, top), (right, bottom), (255, 0, 255), 2)
                            cv2.putText(annotated_frame, "Face", (left, bottom + 20), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

                    frame_count += 1
                    
                    # Encode response
                    _, buffer = cv2.imencode('.jpg', annotated_frame)
                    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
                    await websocket.send_text(f"data:image/jpeg;base64,{jpg_as_text}")

    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error: {e}")
        try:
            await websocket.close()
        except:
            pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5467)

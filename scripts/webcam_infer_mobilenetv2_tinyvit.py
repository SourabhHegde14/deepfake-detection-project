import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
import time
from collections import deque
import threading
import queue
from dataclasses import dataclass
from typing import Tuple
import mediapipe as mp

@dataclass
class DetectionResult:
    is_deepfake: bool
    confidence: float
    distance_status: str
    face_area: float
    processing_time: float
    face_bbox: Tuple[int, int, int, int]

def select_camera(max_devices=5):
    print("🔍 Scanning for available cameras...")
    available_devices = []
    
    for i in range(max_devices):
        cap = cv2.VideoCapture(i)
        if cap.read()[0]:
            print(f"📷 Camera found at index {i}")
            available_devices.append(i)
        cap.release()
    
    if not available_devices:
        print("❌ No cameras found.")
        return None
    
    print("\nSelect camera index:")
    for idx in available_devices:
        print(f"   [{idx}] Camera {idx}")
    
    while True:
        try:
            choice = int(input("👉 Your choice: "))
            if choice in available_devices:
                print(f"✅ Using camera {choice}")
                return choice
            else:
                print("⚠️ Invalid selection.")
        except ValueError:
            print("⚠️ Please enter a valid number.")

class FaceDetector:
    def __init__(self):
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.6
        )
        
    def detect_faces(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_frame)
        
        faces = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w = frame.shape[:2]
                
                x = max(0, int(bbox.xmin * w))
                y = max(0, int(bbox.ymin * h))
                width = min(int(bbox.width * w), w - x)
                height = min(int(bbox.height * h), h - y)
                
                faces.append({
                    'bbox': (x, y, width, height),
                    'area': width * height,
                    'confidence': detection.score[0]
                })
        
        return faces

class DistanceAnalyzer:
    def __init__(self):
        # Adjusted for MUCH closer distances
        self.optimal_face_area_range = (15000, 45000)  # Closer optimal range
        self.very_close_threshold = 60000  # Even closer is okay
        self.too_far_threshold = 8000  # Must be quite close
        self.ideal_center = 30000  # Sweet spot for very close detection
        
    def analyze_distance(self, face_area):
        if face_area > self.very_close_threshold:
            return "TOO CLOSE - Move Back", (0, 0, 255)  # Red
        elif face_area < self.too_far_threshold:
            return "TOO FAR - Move Much Closer", (0, 100, 255)  # Orange
        elif self.optimal_face_area_range[0] <= face_area <= self.optimal_face_area_range[1]:
            if abs(face_area - self.ideal_center) < 5000:
                return "PERFECT DISTANCE", (0, 255, 0)  # Green
            else:
                return "GOOD DISTANCE", (0, 200, 0)  # Light green
        elif face_area > self.optimal_face_area_range[1]:
            return "MOVE BACK SLIGHTLY", (0, 255, 255)  # Yellow
        else:
            return "MOVE CLOSER", (255, 140, 0)  # Orange

class StableBoundingBox:
    def __init__(self, smoothing_factor=0.7):
        self.smoothing_factor = smoothing_factor
        self.last_bbox = None
        
    def update(self, new_bbox):
        if self.last_bbox is None:
            self.last_bbox = new_bbox
            return new_bbox
        
        # Smooth the bounding box
        x = int(self.smoothing_factor * self.last_bbox[0] + (1 - self.smoothing_factor) * new_bbox[0])
        y = int(self.smoothing_factor * self.last_bbox[1] + (1 - self.smoothing_factor) * new_bbox[1])
        w = int(self.smoothing_factor * self.last_bbox[2] + (1 - self.smoothing_factor) * new_bbox[2])
        h = int(self.smoothing_factor * self.last_bbox[3] + (1 - self.smoothing_factor) * new_bbox[3])
        
        self.last_bbox = (x, y, w, h)
        return self.last_bbox

class DeepfakeDetector:
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = self.load_model(model_path)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.confidence_history = deque(maxlen=10)
        
    def load_model(self, model_path):
        try:
            # Simple dummy model for demonstration
            class DummyModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv = nn.Conv2d(3, 32, 3)
                    self.pool = nn.AdaptiveAvgPool2d(1)
                    self.fc = nn.Linear(32, 1)
                
                def forward(self, x):
                    x = self.pool(self.conv(x))
                    return self.fc(x.flatten(1))
            
            model = DummyModel()
            return model.to(self.device)
        except:
            return None
    
    def predict(self, face_image):
        if self.model is None:
            return False, 0.5
        
        try:
            input_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(input_tensor)
                probability = torch.sigmoid(output).item()
            
            self.confidence_history.append(probability)
            smoothed_confidence = np.mean(list(self.confidence_history))
            
            is_deepfake = smoothed_confidence > 0.63
            return is_deepfake, smoothed_confidence
        except:
            return False, 0.63

class RealTimeDeepfakeDetector:
    def __init__(self, model_path=None, camera_id=0):
        self.camera_id = camera_id
        self.cap = None
        self.running = False
        
        # Initialize components
        self.face_detector = FaceDetector()
        self.deepfake_detector = DeepfakeDetector(model_path) if model_path else None
        self.distance_analyzer = DistanceAnalyzer()
        self.stable_bbox = StableBoundingBox()
        
        # Stats tracking
        self.total_frames = 0
        self.deepfake_count = 0
        self.fps_history = deque(maxlen=30)
        self.last_frame_time = time.time()
        
        # Processing queue
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)
        self.current_result = None
        
    def initialize_camera(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not self.cap.isOpened():
            raise ValueError("Could not open camera")
        print("Camera initialized")
        
    def process_frame_worker(self):
        while self.running:
            try:
                if not self.frame_queue.empty():
                    frame = self.frame_queue.get_nowait()
                    result = self.process_frame(frame)
                    
                    if not self.result_queue.full():
                        self.result_queue.put(result)
                    else:
                        try:
                            self.result_queue.get_nowait()
                            self.result_queue.put(result)
                        except queue.Empty:
                            pass
            except queue.Empty:
                time.sleep(0.01)
                
    def process_frame(self, frame):
        start_time = time.time()
        
        faces = self.face_detector.detect_faces(frame)
        
        if not faces:
            return DetectionResult(
                is_deepfake=False,
                confidence=0.0,
                distance_status="NO FACE DETECTED",
                face_area=0,
                processing_time=time.time() - start_time,
                face_bbox=(0, 0, 0, 0)
            )
        
        # Select largest face
        best_face = max(faces, key=lambda f: f['area'])
        bbox = best_face['bbox']
        
        # Update stable bounding box
        stable_bbox = self.stable_bbox.update(bbox)
        
        # Extract face region
        x, y, w, h = stable_bbox
        face_roi = frame[y:y+h, x:x+w]
        
        # Analyze distance
        distance_status, _ = self.distance_analyzer.analyze_distance(best_face['area'])
        
        # Deepfake detection
        is_deepfake, confidence = False, 0.5
        if self.deepfake_detector and face_roi.size > 0:
            is_deepfake, confidence = self.deepfake_detector.predict(face_roi)
        
        return DetectionResult(
            is_deepfake=is_deepfake,
            confidence=confidence,
            distance_status=distance_status,
            face_area=best_face['area'],
            processing_time=time.time() - start_time,
            face_bbox=stable_bbox
        )
    
    def draw_ui(self, frame, result):
        h, w = frame.shape[:2]
        
        # Draw bounding box
        if result and result.face_bbox != (0, 0, 0, 0):
            x, y, w_box, h_box = result.face_bbox
            
            if result.is_deepfake:
                color = (0, 0, 255) if result.confidence > 0.7 else (0, 100, 255)
                label = f"DEEPFAKE ({result.confidence:.2f})"
            else:
                color = (0, 255, 0) if result.confidence < 0.3 else (0, 200, 100)
                label = f"REAL ({1-result.confidence:.2f})"
            
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), color, 3)
            
            # Label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(frame, (x, y - 35), (x + label_size[0] + 10, y), color, -1)
            cv2.putText(frame, label, (x + 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Distance status
            distance_color = self.distance_analyzer.analyze_distance(result.face_area)[1]
            cv2.putText(frame, result.distance_status, (x, y + h_box + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, distance_color, 2)
        
        # Stats panel
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_frame_time) if current_time != self.last_frame_time else 0
        self.fps_history.append(fps)
        self.last_frame_time = current_time
        avg_fps = np.mean(list(self.fps_history))
        
        if result:
            self.total_frames += 1
            if result.is_deepfake:
                self.deepfake_count += 1
        
        # Stats display
        cv2.rectangle(frame, (10, 10), (350, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (350, 120), (255, 255, 255), 2)
        
        stats_text = [
            f"FPS: {avg_fps:.1f}",
            f"Frames: {self.total_frames}",
            f"Deepfakes: {self.deepfake_count}",
            f"Processing: {result.processing_time*1000:.1f}ms" if result else "Processing: 0ms"
        ]
        
        for i, text in enumerate(stats_text):
            cv2.putText(frame, text, (20, 35 + i * 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Instructions
        cv2.putText(frame, "ESC: Exit | SPACE: Reset", (w - 200, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return frame
    
    def run(self):
        try:
            self.initialize_camera()
            self.running = True
            
            # Start processing thread
            processing_thread = threading.Thread(target=self.process_frame_worker)
            processing_thread.daemon = True
            processing_thread.start()
            
            print("Starting deepfake detection...")
            print("Position your face 1-2 feet from camera for optimal detection")
            
            frame_count = 0
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)  # Mirror effect
                
                # Process every 2nd frame
                frame_count += 1
                if frame_count % 2 == 0 and not self.frame_queue.full():
                    self.frame_queue.put(frame.copy())
                
                # Get latest result
                try:
                    while not self.result_queue.empty():
                        self.current_result = self.result_queue.get_nowait()
                except queue.Empty:
                    pass
                
                # Draw UI and display
                display_frame = self.draw_ui(frame, self.current_result)
                cv2.imshow('Real-time Deepfake Detection', display_frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                elif key == ord(' '):  # SPACE - reset stats
                    self.total_frames = 0
                    self.deepfake_count = 0
                    print("Stats reset")
                    
        except Exception as e:
            print(f"Error: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        self.running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Cleanup completed")

def main():
    model_path = "hybrid_deepfake_best.pth"
    
    import os
    if not os.path.exists(model_path):
        print(f"Warning: Model {model_path} not found. Running in demo mode.")
        model_path = None
    
    # Select camera
    camera_id = select_camera()
    if camera_id is None:
        return
    
    detector = RealTimeDeepfakeDetector(model_path=model_path, camera_id=camera_id)
    
    try:
        detector.run()
    except KeyboardInterrupt:
        print("\nDetection interrupted")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        detector.cleanup()

if __name__ == "__main__":
    main()
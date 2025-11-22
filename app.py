import streamlit as st
import cv2
import time
import os
from detectors.yolo_detector import YoloDetector
from detectors.pose_detector import PoseDetector
from utils.draw import draw_boxes
from utils.email_sender import send_email_with_attachment

# Page Config
st.set_page_config(
    page_title="Cheat Detector Pro",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    .status-box {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
    }
    .safe {
        background-color: #1f77b4;
        color: white;
    }
    .danger {
        background-color: #d62728;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🛡️ Settings")
    st.markdown("---")
    
    detection_active = st.toggle("Active Monitoring", value=True)
    
    st.markdown("### Sensitivity")
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5)
    
    st.markdown("### Notifications")
    email_alert = st.checkbox("Enable Email Alerts", value=True)
    
    st.markdown("---")
    st.markdown("### System Status")
    status_placeholder = st.empty()

# Main Content
st.title("🛡️ AI Cheat Detection System")
st.markdown("Real-time proctoring and anomaly detection.")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Live Feed")
    video_placeholder = st.empty()

with col2:
    st.markdown("### Live Analytics")
    
    # Metrics
    head_metric = st.empty()
    yaw_metric = st.empty()
    
    st.markdown("### Alerts")
    alert_placeholder = st.empty()

# Initialize Detectors (Cached to avoid reloading on every rerun)
@st.cache_resource
def load_detectors():
    yolo = YoloDetector("yolov8s.pt")
    pose = PoseDetector()
    return yolo, pose

try:
    yolo, pose = load_detectors()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# Session State for Alert Logic
if 'alert_sent' not in st.session_state:
    st.session_state.alert_sent = False

# Main Loop
if detection_active:
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("Could not open camera.")
    else:
        status_placeholder.success("System Online")
        
        while detection_active:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to read camera feed.")
                break
            
            # Detect
            detections = yolo.detect(frame)
            direction, yaw = pose.get_head_direction(frame)
            
            # Draw
            draw_boxes(frame, detections)
            
            # Logic
            mobile_detected = False
            cheat_detected = False
            
            for d in detections:
                if d["class_id"] == 67: # Mobile
                    mobile_detected = True
                if d["class_id"] in [73, 75]: # Book/Paper
                    cheat_detected = True
            
            # Update UI Metrics
            head_metric.metric("Head Direction", direction)
            yaw_metric.metric("Yaw Angle", f"{yaw:.1f}")
            
            # Alert Logic
            if mobile_detected or cheat_detected:
                alert_placeholder.markdown(
                    f"""<div class='status-box danger'>
                        <h2>⚠️ CHEATING DETECTED</h2>
                        <p>{'Mobile Phone' if mobile_detected else 'Suspicious Material'}</p>
                    </div>""", 
                    unsafe_allow_html=True
                )
                
                if email_alert and not st.session_state.alert_sent:
                    # Save screenshot
                    if not os.path.exists("screenshots"):
                        os.makedirs("screenshots")
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"screenshots/alert_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    
                    # Send Email (Non-blocking ideally, but keeping simple for now)
                    try:
                        send_email_with_attachment(
                            to_email="chaitanyapict24@gmail.com",
                            subject="⚠ Cheating Detected!",
                            body="Cheating detected. Screenshot attached.",
                            attachment_path=filename
                        )
                        st.toast("Email Alert Sent!", icon="📧")
                        st.session_state.alert_sent = True
                    except Exception as e:
                        st.error(f"Failed to send email: {e}")
            else:
                alert_placeholder.markdown(
                    """<div class='status-box safe'>
                        <h2>✅ CLEAR</h2>
                        <p>No anomalies detected</p>
                    </div>""", 
                    unsafe_allow_html=True
                )
                # Reset alert sent if clear for a while? 
                # For now, let's keep it strictly one-shot per session or add a reset button.
                # Or maybe reset if clear for X frames. 
                # To keep it simple matching original logic: "Send email only once" (alert_sent global in main.py)
            
            # Display Video
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            
            # Streamlit rerun check (not strictly needed inside a while loop for video, but good for stopping)
            # However, Streamlit's model is usually "run top to bottom". 
            # A while loop inside the script BLOCKS the rest of the script and sidebar interactions might be laggy.
            # But for a simple video feed, this is the standard "hack".
            # To make buttons work, we might need to check st.session_state or break loop on rerun.
            # Actually, standard Streamlit interaction restarts the script.
            # So if user clicks "Active Monitoring" off, the script reruns, detection_active becomes False, loop doesn't start.
            # But we need to break the loop to let the rerun happen?
            # No, Streamlit handles the interrupt usually.
            
            time.sleep(0.01) # Slight delay to reduce CPU usage
            
        cap.release()
        status_placeholder.warning("Monitoring Paused")
else:
    status_placeholder.info("Monitoring Inactive")
    st.info("Enable 'Active Monitoring' in the sidebar to start.")

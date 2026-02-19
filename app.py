import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile
import supervision as sv
import numpy as np
from collections import defaultdict
import time

st.set_page_config(page_title="Cow Behavior AI", page_icon="🐄", layout="wide")

st.title("🐄 Cow Behavior Tracking AI")
st.markdown("Real-time behavior detection and analysis.")

# Sidebar
st.sidebar.header("Configuration")
confidence = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
model_path = st.sidebar.text_input("Model Path", "d:/Cow_Behavior_Tracking/runs/train/cow_yolo11_gpu_forced2/weights/best.pt")

if st.sidebar.button("Load/Reload Model"):
    try:
        model = YOLO(model_path)
        st.session_state['model'] = model
        st.success(f"Loaded {model_path} successfully!")
    except Exception as e:
        st.error(f"Error loading model: {e}")

# Main Interface
tab1, tab2 = st.tabs(["🔴 Live Detection", "📊 Dashboard"])

with tab1:
    source_type = st.radio("Select Source", ["Upload Video", "Webcam"])
    
    if source_type == "Upload Video":
        uploaded_file = st.file_uploader("Upload a video...", type=["mp4", "mov", "avi"])
        
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False) 
            tfile.write(uploaded_file.read())
            
            cap = cv2.VideoCapture(tfile.name)
            st_frame = st.empty()
            
            # Tracking logic variables (simplified for demo)
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if 'model' in st.session_state:
                    # Added agnostic_nms=True to prevent overlapping class boxes
                    results = st.session_state['model'](frame, conf=confidence, agnostic_nms=True)[0]
                    annotated_frame = results.plot()
                    
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    st_frame.image(frame_rgb, channels="RGB")
                else:
                    st.warning("Please load the model first.")
                    break
                    
                time.sleep(0.01) # Simulate real-time
                
            cap.release()
            
    elif source_type == "Webcam":
        st.warning("Webcam support in Streamlit relies on browser handling. For better performance locally, use 'main.py'.")
        run_webcam = st.checkbox("Start Webcam")
        if run_webcam:
            cap = cv2.VideoCapture(0)
            st_frame = st.empty()
            while cap.isOpened() and run_webcam:
                ret, frame = cap.read()
                if not ret:
                    st.write("Failed to read webcam")
                    break
                    
                if 'model' in st.session_state:
                    results = st.session_state['model'](frame, conf=confidence)[0]
                    annotated_frame = results.plot()
                    frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    st_frame.image(frame_rgb, channels="RGB")
                else:
                    st_frame.image(frame, channels="BGR") # Just show raw feed if no model
                
            cap.release()

with tab2:
    st.header("Daily Summary")
    st.markdown("Sample metrics (mockup):")
    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Eating Time", "4.2 hrs", "+5%")
    col2.metric("Lying Down", "8.5 hrs", "-2%")
    col3.metric("Anomaly Alerts", "2", "Normal")
    
    st.bar_chart({"Eating": 30, "Standing": 45, "Lying": 25, "Drinking": 10})

st.sidebar.markdown("---")
st.sidebar.markdown("v1.0 - CowTracking")

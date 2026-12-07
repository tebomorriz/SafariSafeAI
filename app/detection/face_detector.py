
import cv2
import mediapipe as mp
import math
import time
import winsound

from pathlib import Path
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# SAFARISAFE AI CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"

ALERT_SOUND_PATH = (
    PROJECT_ROOT
    / "assets"
    / "alerts"
    / "Voice_Warning.wav"
)

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# Experimental threshold from calibration
EAR_THRESHOLD = 0.165

# Number of EAR readings used for smoothing
SMOOTHING_WINDOW = 5

# Experimental warning duration for testing
CLOSURE_WARNING_SECONDS = 1.5


# ==========================================
# EAR CALCULATION
# ==========================================

def calculate_ear(landmarks, eye_indices, width, height):

    points = [
        (
            landmarks[index].x * width,
            landmarks[index].y * height
        )
        for index in eye_indices
    ]

    vertical_1 = math.dist(points[1], points[5])
    vertical_2 = math.dist(points[2], points[4])

    horizontal = math.dist(points[0], points[3])

    if horizontal == 0:
        return 0.0

    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    return ear


# ==========================================
# AUDIO WARNING FUNCTION
# ==========================================

def play_warning():

    if not ALERT_SOUND_PATH.is_file():

        print("WARNING: Voice recording not found:")
        print(ALERT_SOUND_PATH)

        return

    try:

        winsound.PlaySound(
            str(ALERT_SOUND_PATH),
            winsound.SND_FILENAME | winsound.SND_ASYNC
        )

        print("DROWSINESS VOICE WARNING ACTIVATED")

    except RuntimeError as error:

        print(f"Audio playback error: {error}")


# ==========================================
# MAIN DRIVER MONITORING FUNCTION
# ==========================================

def start_face_detection():

    if not MODEL_PATH.is_file():

        print("ERROR: Face Landmarker model not found.")
        print(MODEL_PATH)

        return

    if not ALERT_SOUND_PATH.is_file():

        print("WARNING: Voice recording not found.")
        print(ALERT_SOUND_PATH)
        print("Video monitoring will continue without audio.")

    base_options = python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    detector = vision.FaceLandmarker.create_from_options(
        options
    )

    camera = cv2.VideoCapture(1)

    if not camera.isOpened():

        print("Error: Could not access webcam.")

        detector.close()

        return

    print("======================================")
    print("           SAFARISAFE AI")
    print("     Driver Drowsiness Monitoring")
    print("======================================")
    print("Voice warning: Enabled")
    print("Press Q to exit.")

    # Store recent EAR readings
    ear_history = deque(maxlen=SMOOTHING_WINDOW)

    # Track continuous eye closure
    closure_start_time = None

    # Prevent repeated voice warnings
    alert_triggered = False

    # MediaPipe video timestamps
    previous_timestamp_ms = -1

    try:

        while camera.isOpened():

            success, frame = camera.read()

            if not success:

                print("Could not read webcam frame.")

                break

            height, width, _ = frame.shape

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Generate increasing video timestamps
            timestamp_ms = time.monotonic_ns() // 1_000_000

            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp_ms + 1
            )

            previous_timestamp_ms = timestamp_ms

            # Detect facial landmarks
            results = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            current_time = time.monotonic()

            if results.face_landmarks:

                for landmarks in results.face_landmarks:

                    # Calculate both eye EAR values
                    right_ear = calculate_ear(
                        landmarks,
                        RIGHT_EYE,
                        width,
                        height
                    )

                    left_ear = calculate_ear(
                        landmarks,
                        LEFT_EYE,
                        width,
                        height
                    )

                    average_ear = (
                        right_ear + left_ear
                    ) / 2.0

                    # Add reading to smoothing history
                    ear_history.append(average_ear)

                    # Calculate smoothed EAR
                    smoothed_ear = (
                        sum(ear_history) / len(ear_history)
                    )

                    # ==================================
                    # EYE CLOSURE TRACKING
                    # ==================================

                    if smoothed_ear < EAR_THRESHOLD:

                        # Start timer when closure begins
                        if closure_start_time is None:

                            closure_start_time = current_time

                        closure_duration = (
                            current_time - closure_start_time
                        )

                        # Determine monitoring status
                        if closure_duration >= CLOSURE_WARNING_SECONDS:

                            eye_status = "DROWSINESS WARNING"

                            color = (0, 0, 255)

                            # Play voice warning only once
                            # during this closure event.

                            if not alert_triggered:

                                play_warning()

                                alert_triggered = True

                        else:

                            eye_status = "EYES CLOSED"

                            color = (0, 165, 255)

                    else:

                        # Eyes have reopened
                        closure_start_time = None

                        closure_duration = 0.0

                        eye_status = "EYES OPEN"

                        color = (0, 255, 0)

                        # Allow another warning during
                        # the next closure event.

                        alert_triggered = False

                    # ==================================
                    # DISPLAY INFORMATION
                    # ==================================

                    cv2.putText(
                        frame,
                        eye_status,
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Left EAR: {left_ear:.3f}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Right EAR: {right_ear:.3f}",
                        (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Smoothed EAR: {smoothed_ear:.3f}",
                        (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Closure: {closure_duration:.2f}s",
                        (20, 170),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    # Draw eye landmarks
                    for index in RIGHT_EYE + LEFT_EYE:

                        x = int(landmarks[index].x * width)

                        y = int(landmarks[index].y * height)

                        cv2.circle(
                            frame,
                            (x, y),
                            3,
                            (255, 0, 0),
                            -1
                        )

            else:

                # Do not interpret a missing face
                # as closed eyes.

                ear_history.clear()

                closure_start_time = None

                # Reset warning state
                alert_triggered = False

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # ==================================
            # DISPLAY MONITORING WINDOW
            # ==================================

            cv2.imshow(
                "SafariSafe AI - Drowsiness Monitoring",
                frame
            )

            # Exit when Q is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):

                break

    finally:

        camera.release()

        detector.close()

        cv2.destroyAllWindows()

        print("SafariSafe AI monitoring stopped.")


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    start_face_detection()

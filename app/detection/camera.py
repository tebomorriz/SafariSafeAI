
import cv2


def start_camera():

    # Access the default laptop webcam
    camera = cv2.VideoCapture(1)

    # Check whether the camera opened
    if not camera.isOpened():
        print("Error: Could not access webcam.")
        return

    print("SafariSafe AI camera started.")
    print("Press Q to exit.")

    while True:

        # Capture a video frame
        success, frame = camera.read()

        if not success:
            print("Error: Could not read camera frame.")
            break

        # Display the video
        cv2.imshow("SafariSafe AI - Driver Monitoring", frame)

        # Exit when Q is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release camera resources
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_camera()

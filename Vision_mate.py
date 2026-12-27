from ultralytics import YOLO
import cv2
import time
import subprocess
import threading

print("Program started!")


# ============================================================
# LOAD YOLO MODEL
# ============================================================

model = YOLO("yolov8n.pt")

print("Model loaded!")


# ============================================================
# PERSISTENT WINDOWS SPEECH ENGINE
# ============================================================

powershell_script = r'''
Add-Type -AssemblyName System.Speech

$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer

$speaker.Rate = 2
$speaker.Volume = 100

while ($true) {

    $line = [Console]::ReadLine()

    if ($null -eq $line) {
        break
    }

    if ($line -eq "EXIT") {
        break
    }

    if ($line -ne "") {
        $speaker.Speak($line)
    }
}
'''


speech_process = subprocess.Popen(
    [
        "powershell",
        "-NoProfile",
        "-Command",
        powershell_script
    ],
    stdin=subprocess.PIPE,
    text=True
)

print("Speech engine ready!")


# ============================================================
# SPEECH FUNCTION
# ============================================================

speech_lock = threading.Lock()


def speak(text):

    print("SPEAKING:", text)

    with speech_lock:

        try:

            speech_process.stdin.write(
                text + "\n"
            )

            speech_process.stdin.flush()

        except:

            print("Speech error.")


# ============================================================
# OPEN WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Could not open webcam.")
    exit()

print("Webcam opened successfully!")


# ============================================================
# TRACKING MEMORY
# ============================================================

last_spoken = {}

possible_state = {}

state_start_time = {}

last_seen = {}


# ============================================================
# SETTINGS
# ============================================================

STABLE_TIME = 0.15

CONFIDENCE_THRESHOLD = 0.50

DISAPPEAR_TIME = 1.0


# ============================================================
# DISTANCE ESTIMATION
# ============================================================

def estimate_distance(box_height, frame_height):

    ratio = box_height / frame_height

    if ratio > 0.65:

        return "very close"

    elif ratio > 0.35:

        return "close"

    elif ratio > 0.18:

        return "medium"

    else:

        return "far"


# ============================================================
# DISTANCE PRIORITY
# ============================================================

def distance_priority(distance):

    if distance == "very close":

        return 0

    elif distance == "close":

        return 1

    elif distance == "medium":

        return 2

    else:

        return 3


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # READ FRAME
    # --------------------------------------------------------

    ret, frame = cap.read()

    if not ret:

        print("Failed to read frame.")

        break


    # ========================================================
    # YOLO TRACKING
    # ========================================================

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False,
        imgsz=320
    )


    frame_height, frame_width = frame.shape[:2]


    # ========================================================
    # STORE ALL DETECTIONS
    # ========================================================

    detections = []


    for box in results[0].boxes:

        confidence = float(box.conf[0])

        if confidence < CONFIDENCE_THRESHOLD:

            continue


        if box.id is None:

            continue


        # ----------------------------------------------------
        # TRACK ID
        # ----------------------------------------------------

        track_id = int(box.id[0])


        # ----------------------------------------------------
        # OBJECT NAME
        # ----------------------------------------------------

        class_id = int(box.cls[0])

        object_name = model.names[class_id]


        object_id = f"{object_name}_{track_id}"


        # ----------------------------------------------------
        # UPDATE LAST SEEN
        # ----------------------------------------------------

        last_seen[object_id] = time.time()


        # ----------------------------------------------------
        # BOUNDING BOX
        # ----------------------------------------------------

        x1, y1, x2, y2 = box.xyxy[0]

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)


        # ====================================================
        # DIRECTION
        # ====================================================

        center_x = (x1 + x2) // 2


        if center_x < frame_width * 0.30:

            direction = "left"

        elif center_x > frame_width * 0.70:

            direction = "right"

        else:

            direction = "center"


        # ====================================================
        # DISTANCE
        # ====================================================

        box_height = y2 - y1

        distance = estimate_distance(
            box_height,
            frame_height
        )


        # ====================================================
        # CURRENT STATE
        # ====================================================

        state = (
            object_name,
            direction,
            distance
        )


        # ====================================================
        # STORE DETECTION
        # ====================================================

        detections.append(
            {
                "object_id": object_id,
                "object_name": object_name,
                "track_id": track_id,
                "direction": direction,
                "distance": distance,
                "state": state,
                "center_x": center_x,
                "box": (x1, y1, x2, y2)
            }
        )


    # ========================================================
    # PRIORITISE OBJECTS
    # ========================================================

    if len(detections) > 0:

        detections.sort(
            key=lambda item: (
                distance_priority(
                    item["distance"]
                ),
                abs(
                    item["center_x"]
                    -
                    frame_width / 2
                )
            )
        )


        highest_priority = detections[0]


        print(
            "Priority:",
            highest_priority["object_name"],
            "|",
            highest_priority["direction"],
            "|",
            highest_priority["distance"]
        )


    # ========================================================
    # PROCESS DETECTIONS
    # ========================================================

    for detection in detections:

        object_id = detection["object_id"]

        object_name = detection["object_name"]

        track_id = detection["track_id"]

        direction = detection["direction"]

        distance = detection["distance"]

        state = detection["state"]

        x1, y1, x2, y2 = detection["box"]


        # ====================================================
        # FIRST TIME SEEING OBJECT
        # ====================================================

        if object_id not in last_spoken:

            last_spoken[object_id] = state


            # Only immediately announce the highest priority
            # object in the current frame.

            if object_id == highest_priority["object_id"]:

                speak(
                    f"{object_name}, "
                    f"{direction}, "
                    f"{distance}"
                )


        # ====================================================
        # OBJECT ALREADY KNOWN
        # ====================================================

        else:

            previous_state = last_spoken[object_id]


            # ------------------------------------------------
            # NOTHING CHANGED
            # ------------------------------------------------

            if state == previous_state:

                possible_state.pop(
                    object_id,
                    None
                )

                state_start_time.pop(
                    object_id,
                    None
                )


            # ------------------------------------------------
            # SOMETHING CHANGED
            # ------------------------------------------------

            else:

                if (
                    object_id not in possible_state
                    or
                    possible_state[object_id] != state
                ):

                    possible_state[object_id] = state

                    state_start_time[object_id] = time.time()


                else:

                    elapsed = (
                        time.time()
                        -
                        state_start_time[object_id]
                    )


                    if elapsed >= STABLE_TIME:

                        last_spoken[object_id] = state


                        # Only speak if this object
                        # is currently the priority.

                        if (
                            object_id
                            ==
                            highest_priority["object_id"]
                        ):

                            speak(
                                f"{object_name}, "
                                f"{direction}, "
                                f"{distance}"
                            )


                        possible_state.pop(
                            object_id,
                            None
                        )

                        state_start_time.pop(
                            object_id,
                            None
                        )


        # ====================================================
        # DRAW BOX
        # ====================================================

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


        # ====================================================
        # LABEL
        # ====================================================

        label = (
            f"{object_name} "
            f"ID:{track_id} | "
            f"{direction} | "
            f"{distance}"
        )


        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


    # ========================================================
    # CHECK DISAPPEARED OBJECTS
    # ========================================================

    current_time = time.time()


    for object_id in list(last_seen.keys()):

        time_since_seen = (
            current_time
            -
            last_seen[object_id]
        )


        if time_since_seen > DISAPPEAR_TIME:

            last_seen.pop(
                object_id,
                None
            )

            last_spoken.pop(
                object_id,
                None
            )

            possible_state.pop(
                object_id,
                None
            )

            state_start_time.pop(
                object_id,
                None
            )


    # ========================================================
    # SHOW WEBCAM
    # ========================================================

    cv2.imshow(
        "VisionMate",
        frame
    )


    # ========================================================
    # QUIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()


try:

    speech_process.stdin.write(
        "EXIT\n"
    )

    speech_process.stdin.flush()

    speech_process.wait(
        timeout=3
    )

except:

    speech_process.kill()


print("VisionMate stopped!")

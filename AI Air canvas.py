import cv2
import numpy as np

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = 0, 0

# Color options (BGR)
colors = [(255,0,255),(255,0,0),(0,255,0),(0,255,255),(0,0,0)]
color_names = ["PURPLE","BLUE","GREEN","YELLOW","ERASER"]
current_color = colors[0]

def draw_palette(img):
    h, w, _ = img.shape
    box_w = w // len(colors)

    for i, col in enumerate(colors):
        x1 = i * box_w
        x2 = (i+1) * box_w
        cv2.rectangle(img, (x1,0), (x2,60), col, -1)
        cv2.putText(img, color_names[i], (x1+10,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h,w,3), dtype=np.uint8)

    draw_palette(frame)

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Blue color range (you can change)
    lower = np.array([100, 150, 50])
    upper = np.array([140, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    # Remove noise
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)

        if cv2.contourArea(c) > 1000:
            x, y, w_box, h_box = cv2.boundingRect(c)
            cx = x + w_box // 2
            cy = y + h_box // 2

            cv2.circle(frame, (cx, cy), 10, current_color, -1)

            # Select color
            if cy < 60:
                box_w = frame.shape[1] // len(colors)
                idx = cx // box_w
                if idx < len(colors):
                    current_color = colors[idx]
                prev_x, prev_y = 0, 0

            else:
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = cx, cy

                thickness = 40 if current_color == (0,0,0) else 8
                cv2.line(canvas, (prev_x, prev_y), (cx, cy), current_color, thickness)

                prev_x, prev_y = cx, cy

    # Merge canvas
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.putText(frame, "Use blue object to draw | C: Clear | Q: Quit",
                (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.imshow("Air Canvas (No Mediapipe)", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        canvas = np.zeros((h,w,3), dtype=np.uint8)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Error opening video stream or file")
    exit(0)

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    gray =  cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    cv.imshow('Gray', gray)
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    yellow_mask = cv.inRange(hsv, lower_yellow, upper_yellow)
    
    yellow_contours, _ = cv.findContours(yellow_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    frame_with_detections = frame.copy()
    
    for yellow_contour in yellow_contours:
        yellow_area = cv.contourArea(yellow_contour)
        if yellow_area > 1000: 
            
            x, y, w, h = cv.boundingRect(yellow_contour)
            
            roi = frame[y:y+h, x:x+w]
            roi_gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
            
            _, black_mask = cv.threshold(roi_gray, 80, 255, cv.THRESH_BINARY_INV)
            
            black_contours, _ = cv.findContours(black_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            
            for black_contour in black_contours:
                black_area = cv.contourArea(black_contour)
                if 1000 < black_area < yellow_area * 0.5: 
                    
                    adjusted_contour = black_contour + [x, y]
                    
                    cv.drawContours(frame_with_detections, [adjusted_contour], -1, (0, 0, 255), 2)
                    
                    cv.rectangle(frame_with_detections, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
    
    cv.imshow('Original', frame)
    cv.imshow('Yellow Mask', yellow_mask)
    cv.imshow('Detections', frame_with_detections)

    if cv.waitKey(1) == ord('q'):
        break
    
cap.release()
cv.destroyAllWindows()
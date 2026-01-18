import cv2
import numpy as np
import glob
import os
import math
import sys

class LaneAnalysisSystem:
    def __init__(self):
        self.car_cascade = cv2.CascadeClassifier('cars.xml')

    def detect_and_draw_cars(self, img, result_img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Increased minNeighbors from 3 to 6 to reduce false positives
        # Added minSize to ignore small noisy detections
        cars = self.car_cascade.detectMultiScale(gray, 1.1, 6, minSize=(50, 50))
        
        for (x, y, w, h) in cars:
            # Draw rectangle around car
            cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(result_img, "Car", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        return result_img

    def preprocess(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        _, white_mask = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_yellow = np.array([18, 50, 50])
        upper_yellow = np.array([40, 255, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        combined = cv2.bitwise_or(white_mask, yellow_mask)
        
        blur = cv2.GaussianBlur(combined, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        
        return edges

    def region_of_interest(self, edges, h, w):
        mask = np.zeros_like(edges)
        polygon = np.array([[
            (int(w * 0.0), h),
            (int(w * 0.30), int(h * 0.50)),
            (int(w * 0.70), int(h * 0.50)),
            (int(w * 1.0), h)
        ]], dtype=np.int32)
        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(edges, mask)

    def detect_lines(self, edges):
        lines = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi / 180,
            threshold=15, minLineLength=25, maxLineGap=150
        )
        return lines

    def check_dash_type(self, img, x1, y1, x2, y2):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        length = int(math.sqrt((x2 - x1)**2 + (y2 - y1)**2))
        if length == 0:
            return "Solid"
        
        samples = []
        for i in range(0, length, 3):
            t = i / length
            px, py = int(x1 + t * (x2 - x1)), int(y1 + t * (y2 - y1))
            if 0 <= px < w and 0 <= py < h:
                samples.append(gray[py, px])
        
        if len(samples) < 10:
            return "Solid"
        
        mean_val = np.mean(samples)
        transitions = sum(1 for i in range(1, len(samples)) 
                         if (samples[i] > mean_val) != (samples[i-1] > mean_val))
        
        return "Dashed" if transitions > 4 else "Solid"

    def get_lane_stats(self, img, lx1, ly1, lx2, ly2, rx1, ry1, rx2, ry2):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        pts = np.array([[lx1, ly1], [lx2, ly2], [rx2, ry2], [rx1, ry1]], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        
        masked = gray[mask == 255]
        if len(masked) == 0:
            return 255, 255, False
        
        mean_brightness = np.mean(masked)
        high_brightness = np.percentile(masked, 95)
        
        very_bright_ratio = np.sum(masked > 200) / len(masked)
        has_internal_lines = very_bright_ratio > 0.05
        
        return mean_brightness, high_brightness, has_internal_lines

    def fit_lane_line(self, points, h, y_bottom, y_top):
        """Fit line and return x coordinates at y_bottom and y_top."""
        if len(points) < 4:
            return None
        points = np.array(points)
        y = points[:, 1]
        x = points[:, 0]
        if len(set(y)) < 2:
            return None
        coeffs = np.polyfit(y, x, 1)
        
        x_bottom = int(coeffs[0] * y_bottom + coeffs[1])
        x_top = int(coeffs[0] * y_top + coeffs[1])
        
        return (x_bottom, int(y_bottom), x_top, int(y_top))

    def find_line_groups(self, lines, h, w):
        if lines is None:
            return []
        
        segments = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            
            if abs(slope) < 0.15 or abs(slope) > 8.0:
                continue
            
            mid_x = (x1 + x2) / 2
            
            segments.append({
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'slope': slope, 'mid_x': mid_x,
                'points': [(x1, y1), (x2, y2)]
            })
        
        if not segments:
            return []
        
        segments.sort(key=lambda s: s['mid_x'])
        
        groups = []
        current_group = [segments[0]]
        threshold = w * 0.08
        
        for seg in segments[1:]:
            if abs(seg['mid_x'] - np.mean([s['mid_x'] for s in current_group])) < threshold:
                current_group.append(seg)
            else:
                groups.append(current_group)
                current_group = [seg]
        groups.append(current_group)
        
        result = []
        for group in groups:
            avg_x = np.mean([s['mid_x'] for s in group])
            avg_slope = np.mean([s['slope'] for s in group])
            all_points = []
            for s in group:
                all_points.extend(s['points'])
            result.append({
                'mid_x': avg_x,
                'slope': avg_slope,
                'points': all_points,
                'count': len(group)
            })
        
        return result

    def process_frame(self, img, fname="frame"):
        if img is None:
            return None
        h, w = img.shape[:2]
        cx = w // 2
        
        edges = self.preprocess(img)
        roi_edges = self.region_of_interest(edges, h, w)
        raw_lines = self.detect_lines(roi_edges)
        
        groups = self.find_line_groups(raw_lines, h, w)
        
        # Prepare result image (copy of original)
        result = img.copy()
        
        if len(groups) < 2:
            cv2.putText(result, "Lane Not Detected", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            # Detect cars even if lane not found
            result = self.detect_and_draw_cars(img, result)
            return result
        
        y_bottom = h
        y_top = int(h * 0.60)  # Draw lane up to 60% of image height (not all the way to horizon)
        
        candidates = []
        
        # Try all pairs of adjacent groups
        for i in range(len(groups) - 1):
            left_g = groups[i]
            right_g = groups[i + 1]
            
            left_line = self.fit_lane_line(left_g['points'], h, y_bottom, y_top)
            right_line = self.fit_lane_line(right_g['points'], h, y_bottom, y_top)
            
            if left_line is None or right_line is None:
                continue
            
            lx1, ly1, lx2, ly2 = left_line
            rx1, ry1, rx2, ry2 = right_line
            
            # Left should be left of right at BOTTOM
            if lx1 >= rx1:
                continue
            
            # At TOP (y_top), they can be closer but should not have crossed
            # Allow some margin for convergence
            if lx2 > rx2 + w * 0.02:  # Allow 2% overlap due to convergence
                continue
            
            lane_width = rx1 - lx1  # Width at bottom
            width_ratio = lane_width / w
            
            # Width filter
            if width_ratio < 0.10 or width_ratio > 0.55:
                continue
            
            # Get brightness stats
            mean_bright, high_bright, has_internal_lines = self.get_lane_stats(
                img, lx1, ly1, lx2, ly2, rx1, ry1, rx2, ry2)
            
            score = 0
            
            # DIVIDER DETECTION
            if has_internal_lines:
                score -= 1000
            
            if high_bright > 200:
                score -= 800
            elif high_bright > 170:
                score -= 400
            
            if mean_bright > 130:
                score -= 400
            elif mean_bright > 110:
                score -= 200
            
            # Centrality - prefer lanes near center
            center = (lx1 + rx1) / 2
            score += 100 - abs(center - cx) / w * 100
            
            # Width preference
            if 0.18 <= width_ratio <= 0.38:
                score += 150
            elif 0.14 <= width_ratio <= 0.45:
                score += 80
            elif 0.12 <= width_ratio <= 0.52:
                score += 30
            
            # Dashed bonus
            l_type = self.check_dash_type(img, lx1, ly1, lx2, ly2)
            r_type = self.check_dash_type(img, rx1, ry1, rx2, ry2)
            if l_type == "Dashed":
                score += 100
            if r_type == "Dashed":
                score += 100
            
            candidates.append({
                'left': left_line,
                'right': right_line,
                'score': score,
                'width_ratio': width_ratio
            })
        
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        if candidates:
            best = candidates[0]
            lx1, ly1, lx2, ly2 = best['left']
            rx1, ry1, rx2, ry2 = best['right']
            
            pts = np.array([[lx1, ly1], [lx2, ly2], [rx2, ry2], [rx1, ry1]], dtype=np.int32)
            overlay = result.copy()
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
            result = cv2.addWeighted(overlay, 0.3, result, 0.7, 0)
            
            l_type = self.check_dash_type(img, lx1, ly1, lx2, ly2)
            r_type = self.check_dash_type(img, rx1, ry1, rx2, ry2)
            
            l_col = (0, 255, 255) if l_type == "Dashed" else (255, 0, 0)
            r_col = (0, 255, 255) if r_type == "Dashed" else (255, 0, 0)
            cv2.line(result, (lx1, ly1), (lx2, ly2), l_col, 5)
            cv2.line(result, (rx1, ry1), (rx2, ry2), r_col, 5)
            
            cv2.putText(result, f"L: {l_type}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, l_col, 2)
            cv2.putText(result, f"R: {r_type}", (w - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, r_col, 2)
        else:
            cv2.putText(result, "Lane Not Detected", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Detect and draw cars (draw ON TOP of everything)
        result = self.detect_and_draw_cars(img, result)
        
        return result

    def process_and_visualize(self, img_path, output_dir="output"):
        img = cv2.imread(img_path)
        if img is None:
            return
        
        fname = os.path.basename(img_path)
        result = self.process_frame(img, fname=fname)
        
        os.makedirs(output_dir, exist_ok=True)
        cv2.imwrite(os.path.join(output_dir, f"result_{fname}"), result)
        print(f"Processed {fname}")
        
    def process_video(self, video_path, output_path="output/result_video.mp4"):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error opening video {video_path}")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        
        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {video_path} ({total_frames} frames)")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            result = self.process_frame(frame, fname=f"frame_{frame_count}")
            out.write(result)
            
            frame_count += 1
            if frame_count % 50 == 0:
                print(f"  Frame {frame_count}/{total_frames}")
        
        cap.release()
        out.release()
        print(f"Video saved to {output_path}")

def main():
    sys = LaneAnalysisSystem()
    
    # Process images
    files = sorted(glob.glob("roads/*.jpg") + glob.glob("roads/*.png"))
    for f in files:
        sys.process_and_visualize(f)
        
    # Process video if exists
    video_files = glob.glob("*.mp4")
    for v in video_files:
        sys.process_video(v)

if __name__ == "__main__":
    main()

from tracknet import BallTrackerNet
import torch
import cv2
import numpy as np
from scipy.spatial import distance
from tqdm import tqdm

class BallDetector:
    def __init__(self, path_model=None, device='cuda'):
        self.model = BallTrackerNet(input_channels=9, out_channels=256)
        self.device = device
        if path_model:
            self.model.load_state_dict(torch.load(path_model, map_location=device))
            self.model = self.model.to(device)
            self.model.eval()
        self.width = 640
        self.height = 360

    def infer_model(self, frames):
        """ Run pretrained model on a consecutive list of frames
        :params
            frames: list of consecutive video frames
        :return
            ball_track: list of detected ball points
        """
        ball_track = [(None, None)]*2
        prev_pred = [None, None]
        if len(frames) == 0:
            return ball_track

        orig_height, orig_width = frames[0].shape[:2]
        scale_x = orig_width / float(self.width)
        scale_y = orig_height / float(self.height)
        
        # Pre-allocate resized frame arrays to avoid repeated allocations
        img_resized = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img_prev_resized = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img_preprev_resized = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        with torch.no_grad():  # Disable gradient computation for inference
            for num in tqdm(range(2, len(frames))):
                cv2.resize(frames[num], (self.width, self.height), dst=img_resized)
                cv2.resize(frames[num-1], (self.width, self.height), dst=img_prev_resized)
                cv2.resize(frames[num-2], (self.width, self.height), dst=img_preprev_resized)
                
                # Concatenate and normalize in one step
                imgs = np.concatenate((img_resized, img_prev_resized, img_preprev_resized), axis=2)
                imgs = imgs.astype(np.float32) / 255.0
                imgs = np.rollaxis(imgs, 2, 0)
                inp = torch.from_numpy(imgs).unsqueeze(0).float().to(self.device)

                out = self.model(inp)
                output = out.argmax(dim=1).cpu().numpy()
                x_pred, y_pred = self.postprocess(output, prev_pred, scale_x=scale_x, scale_y=scale_y)
                prev_pred = [x_pred, y_pred]
                ball_track.append((x_pred, y_pred))
        return ball_track

    def postprocess(self, feature_map, prev_pred, scale_x=2.0, scale_y=2.0, max_dist=80):
        """
        :params
            feature_map: feature map with shape (1,360,640)
            prev_pred: [x,y] coordinates of ball prediction from previous frame
            scale_x: horizontal scale to convert to original frame size
            scale_y: vertical scale to convert to original frame size
            max_dist: maximum distance from previous ball detection to remove outliers
        :return
            x,y ball coordinates
        """
        feature_map *= 255
        feature_map = feature_map.reshape((self.height, self.width))
        feature_map = feature_map.astype(np.uint8)
        ret, heatmap = cv2.threshold(feature_map, 127, 255, cv2.THRESH_BINARY)
        circles = cv2.HoughCircles(heatmap, cv2.HOUGH_GRADIENT, dp=1, minDist=1, param1=50, param2=2, minRadius=2,
                                   maxRadius=7)
        x, y = None, None
        if circles is not None:
            if prev_pred[0]:
                for i in range(len(circles[0])):
                    x_temp = circles[0][i][0]*scale_x
                    y_temp = circles[0][i][1]*scale_y
                    dist = distance.euclidean((x_temp, y_temp), prev_pred)
                    if dist < max_dist:
                        x, y = x_temp, y_temp
                        break                
            else:
                x = circles[0][0][0]*scale_x
                y = circles[0][0][1]*scale_y
        return x, y

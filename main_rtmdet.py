import cv2
import argparse
import numpy as np

class rtmdet():
    def __init__(self, yolo_type, confThreshold=0.5, nmsThreshold=0.5, objThreshold=0.5):
        with open('coco.names', 'rt') as f:
            self.classes = f.read().rstrip('\n').split('\n')
        self.colors = [np.random.randint(0, 255, size=3).tolist() for _ in range(len(self.classes))]
        self.num_classes = len(self.classes)
        
        self.net = cv2.dnn.readNet(yolo_type + '.onnx')
        self.confThreshold = confThreshold
        self.nmsThreshold = nmsThreshold
        self.objThreshold = objThreshold
        
        # Input size
        self.input_size = (640, 640)
    
    def postprocess(self, frame, cls_outputs, reg_outputs):
        """Post-process RTMDet outputs"""
        frameHeight, frameWidth = frame.shape[:2]
        
        classIds = []
        confidences = []
        boxes = []
        
        # Process each scale output
        for i in range(len(cls_outputs)):
            cls_out = cls_outputs[i]
            reg_out = reg_outputs[i]
            
            bs, _, ny, nx = cls_out.shape
            
            # Calculate stride for this scale
            stride_h = self.input_size[0] / ny
            stride_w = self.input_size[1] / nx
            
            # Reshape outputs
            # cls_out is already sigmoid applied
            cls_pred = cls_out.transpose(0, 2, 3, 1).reshape(-1, self.num_classes)
            reg_pred = reg_out.transpose(0, 2, 3, 1).reshape(-1, 4)
            
            # Generate grid
            xv, yv = np.meshgrid(np.arange(nx), np.arange(ny))
            grid = np.stack((xv, yv), axis=-1).astype(np.float32)
            
            # Decode box coordinates using distance format
            # RTMDet predicts distances from center to left, top, right, bottom
            lt = (grid - reg_pred[:, :2]) * np.array([stride_w, stride_h])
            rb = (grid + reg_pred[:, 2:]) * np.array([stride_w, stride_h])
            
            # Convert to (left, top, width, height) format
            left = lt[:, 0]
            top = lt[:, 1]
            width = rb[:, 0] - lt[:, 0]
            height = rb[:, 1] - lt[:, 1]
            
            # Filter by confidence
            max_scores = np.max(cls_pred, axis=1)
            max_class_ids = np.argmax(cls_pred, axis=1)
            
            mask = max_scores > self.confThreshold
            for j in range(len(max_scores)):
                if mask[j]:
                    classIds.append(int(max_class_ids[j]))
                    confidences.append(float(max_scores[j]))
                    boxes.append([left[j], top[j], width[j], height[j]])
        
        # NMS
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.confThreshold, self.nmsThreshold)
        for i in indices:
            i = i[0]
            box = boxes[i]
            left = int(box[0])
            top = int(box[1])
            width = int(box[2])
            height = int(box[3])
            frame = self.drawPred(frame, classIds[i], confidences[i], left, top, left + width, top + height)
        
        return frame
    
    def drawPred(self, frame, classId, conf, left, top, right, bottom):
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), thickness=2)
        
        label = '%.2f' % conf
        label = '%s:%s' % (self.classes[classId], label)
        
        labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(top, labelSize[1])
        cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), thickness=1)
        return frame
    
    def detect(self, srcimg):
        # Preprocess
        blob = cv2.dnn.blobFromImage(srcimg, 1 / 255.0, self.input_size, [0, 0, 0], swapRB=True, crop=False)
        self.net.setInput(blob)
        
        # Get output layer names
        out_names = self.net.getUnconnectedOutLayersNames()
        
        # Forward pass
        outs = self.net.forward(out_names)
        
        # Split outputs into cls and reg
        # Output order: cls_out0, cls_out1, cls_out2, reg_out0, reg_out1, reg_out2
        num_outputs = len(outs)
        cls_outputs = outs[:num_outputs // 2]
        reg_outputs = outs[num_outputs // 2:]
        
        return cls_outputs, reg_outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgpath", type=str, default='bus.jpg', help="image path")
    parser.add_argument('--net_type', default='rtmdet_s', 
                       choices=['rtmdet_tiny', 'rtmdet_s', 'rtmdet_m', 'rtmdet_l', 'rtmdet_x'])
    parser.add_argument('--confThreshold', default=0.5, type=float, help='class confidence')
    parser.add_argument('--nmsThreshold', default=0.5, type=float, help='nms iou thresh')
    parser.add_argument('--objThreshold', default=0.5, type=float, help='object confidence')
    args = parser.parse_args()
    
    yolonet = rtmdet(args.net_type, confThreshold=args.confThreshold, 
                     nmsThreshold=args.nmsThreshold, objThreshold=args.objThreshold)
    srcimg = cv2.imread(args.imgpath)
    
    cls_outs, reg_outs = yolonet.detect(srcimg)
    srcimg = yolonet.postprocess(srcimg, cls_outs, reg_outs)
    
    winName = 'RTMDet Deep learning object detection in OpenCV'
    cv2.namedWindow(winName, cv2.WINDOW_NORMAL)
    cv2.imshow(winName, srcimg)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

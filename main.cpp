#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace cv::dnn;

struct Detection {
    int class_id;
    float confidence;
    Rect box;
    Mat mask; // Für die Segmentierung (optional)
};

int main(int argc, char** argv) {
    // Parameter (analog zu argparse)
    std::string inputPath = "../Videos/roadRearVideo.mp4";
    std::string outputPath = "../Videos/output.mp4";
    std::string modelPath = "../Models/yolov8n-seg.onnx";
    float confThreshold = 0.25f;

    // 1. Modell laden
    Net net = readNetFromONNX(modelPath);
    // Wenn möglich, GPU nutzen
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);

    // 2. Video laden
    VideoCapture cap(inputPath);
    if (!cap.isOpened()) {
        std::cerr << "Fehler: Video konnte nicht geöffnet werden." << std::endl;
        return -1;
    }

    int width = (int)cap.get(CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(CAP_PROP_FRAME_HEIGHT);
    double fps = cap.get(CAP_PROP_FPS);

    VideoWriter out(outputPath, VideoWriter::fourcc('m', 'p', '4', 'v'), fps, Size(width, height));

    Mat frame;
    while (cap.read(frame)) {

        Mat blob = blobFromImage(frame, 1/255.0, Size(640, 640), Scalar(0,0,0), true, false);
        net.setInput(blob);

        // 5. Inference
        std::vector<Mat> outputs;
        net.forward(outputs, net.getUnconnectedOutLayersNames());

        // 6. Post-processing

        Mat detOutput = outputs[0]; // Bei YOLOv8-seg ist [0] die Detektion
        // Falls das Shape [1, 84, 8400] ist, müssen wir es auf [84, 8400] reduzieren
        if (detOutput.dims == 3) {
            detOutput = Mat(detOutput.size[1], detOutput.size[2], CV_32F, detOutput.ptr<float>());
        }
        transpose(detOutput, detOutput); // Nun [8400, 84] -> 8400 Zeilen mit je 84 Werten

        std::vector<Rect> boxes;
        std::vector<float> confidences;
        std::vector<int> class_ids;

        // WICHTIG: Faktoren für die Skalierung von 640x640 zurück auf Videogröße
        float x_factor = (float)frame.cols / 640.0f;
        float y_factor = (float)frame.rows / 640.0f;

        for (int i = 0; i < detOutput.rows; ++i) {
            float* data = detOutput.ptr<float>(i);
            // data[0..3] sind x_center, y_center, width, height
            // data[4..83] sind die Scores für 80 Klassen
            Mat scores(1, 80, CV_32F, data + 4); 
            Point classIdPoint;
            double max_score;
            minMaxLoc(scores, 0, &max_score, 0, &classIdPoint);

            if (max_score > confThreshold) {
                float cx = data[0];
                float cy = data[1];
                float w  = data[2];
                float h  = data[3];

                // Umwandlung von Center zu Top-Left Corner + Skalierung
                int left   = int((cx - 0.5 * w) * x_factor);
                int top    = int((cy - 0.5 * h) * y_factor);
                int width  = int(w * x_factor);
                int height = int(h * y_factor);

                boxes.push_back(Rect(left, top, width, height));
                confidences.push_back((float)max_score);
                class_ids.push_back(classIdPoint.x);
            }
        }

        // NMS: Entfernt überlagernde Boxen
        std::vector<int> indices;
        dnn::NMSBoxes(boxes, confidences, confThreshold, 0.45f, indices);

        for (int idx : indices) {
            Rect box = boxes[idx];
            // Zeichne die Box
            rectangle(frame, box, Scalar(0, 255, 0), 2);
            
            // Label hinzufügen
            std::string label = "ID " + std::to_string(class_ids[idx]) + ": " + std::to_string(confidences[idx]).substr(0, 4);
            int baseLine;
            Size labelSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            rectangle(frame, Rect(box.x, box.y - labelSize.height - 5, labelSize.width, labelSize.height + 5), Scalar(0, 255, 0), FILLED);
            putText(frame, label, Point(box.x, box.y - 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
        }

// ... danach imshow und out.write ...
        
        putText(frame, "YOLOv8 Processing...", Point(30, 30), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 0), 2);
        imshow("YOLOv8 Detection (C++)", frame);
        out.write(frame);

        if (waitKey(1) == 'q') break;
    }

    cap.release();
    out.release();
    destroyAllWindows();

    return 0;
}
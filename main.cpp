#include <dlib/dnn.h>
#include <dlib/image_processing.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/opencv.h>
#include <dlib/image_io.h>

#include <opencv2/opencv.hpp>

#include <iostream>
#include <vector>
#include <cmath>

using namespace dlib;
using namespace std;

// -------------------- NETWORK --------------------

template <template <int,template<typename>class,int,typename> class block, int N, template<typename>class BN, typename SUBNET>
using residual = add_prev1<block<N,BN,1,tag1<SUBNET>>>;

template <template <int,template<typename>class,int,typename> class block, int N, template<typename>class BN, typename SUBNET>
using residual_down = add_prev2<avg_pool<2,2,2,2,skip1<tag2<block<N,BN,2,tag1<SUBNET>>>>>>;

template <int N, template <typename> class BN, int stride, typename SUBNET>
using block  = BN<con<N,3,3,1,1,relu<BN<con<N,3,3,stride,stride,SUBNET>>>>>;

template <int N, typename SUBNET> using ares      = relu<residual<block,N,affine,SUBNET>>;
template <int N, typename SUBNET> using ares_down = relu<residual_down<block,N,affine,SUBNET>>;

template <typename SUBNET> using alevel0 = ares_down<256,SUBNET>;
template <typename SUBNET> using alevel1 = ares<256,ares<256,ares_down<256,SUBNET>>>;
template <typename SUBNET> using alevel2 = ares<128,ares<128,ares_down<128,SUBNET>>>;
template <typename SUBNET> using alevel3 = ares<64,ares<64,ares<64,ares_down<64,SUBNET>>>>;
template <typename SUBNET> using alevel4 = ares<32,ares<32,ares<32,SUBNET>>>;

using anet_type = loss_metric<
    fc_no_bias<128,
    avg_pool_everything<
    alevel0<
    alevel1<
    alevel2<
    alevel3<
    alevel4<
    max_pool<3,3,2,2,
    relu<affine<con<32,7,7,2,2,
    input_rgb_image_sized<150>
    >>>>>>>>>>>>;

// ------------------------------------------------

// -------------------- TRACKING --------------------

struct PersonTrack
{
    int id;
    std::vector<double> areas;
    matrix<float,0,1> last_embedding;
    int last_seen_frame;
    bool active;
};

// GLOBAL STATE
std::vector<PersonTrack> tracks;
int next_id = 0;
int frame_count = 0;

// -------------------- CALLBACK --------------------

void on_person_entered(int id)
{
    cout << ">>> CALLBACK: Person " << id << " ENTERED threshold" << endl;

    // 🔌 Put your communication here:
    // - send TCP message
    // - write to file
    // - trigger GPIO
    // - publish MQTT
}

// ------------------------------------------------

// -------------------- UTILS --------------------

double embedding_distance(const matrix<float,0,1>& a,
                          const matrix<float,0,1>& b)
{
    return length(a - b);
}

int match_track(const matrix<float,0,1>& emb, double threshold = 0.6)
{
    int best_id = -1;
    double best_dist = threshold;

    for (auto& t : tracks)
    {
        double d = embedding_distance(emb, t.last_embedding);
        if (d < best_dist)
        {
            best_dist = d;
            best_id = t.id;
        }
    }
    return best_id;
}

double compute_trend(const std::vector<double>& a)
{
    if (a.size() < 5) return 0.0;

    double sum = 0;
    for (size_t i = 1; i < a.size(); ++i)
        sum += (a[i] - a[i - 1]);

    return sum / (a.size() - 1);
}

double smooth_area(const std::vector<double>& a)
{
    int k = std::min((int)a.size(), 5);
    double sum = 0;
    for (int i = a.size() - k; i < (int)a.size(); ++i)
        sum += a[i];
    return sum / k;
}

// ------------------------------------------------

int main(int argc, char** argv)
{

    int cam_index = 0; // default

    if (argc > 1)
    {
        try
        {
            cam_index = std::stoi(argv[1]);
        }
        catch (...)
        {
            std::cerr << "Invalid camera index. Using default (0)." << std::endl;
        }
    }

    std::cout << "Using camera index: " << cam_index << std::endl;

    try
    {
        frontal_face_detector detector = get_frontal_face_detector();

        shape_predictor sp;
        deserialize("../models/shape_predictor_5_face_landmarks.dat") >> sp;

        anet_type net;
        deserialize("../models/dlib_face_recognition_resnet_model_v1.dat") >> net;

        cv::VideoCapture cap(cam_index);
        if (!cap.isOpened())
        {
            cout << "Cannot open camera" << endl;
            return 1;
        }

        cout << "Camera started. Press ESC to exit." << endl;

        while (true)
        {
            frame_count++;

            cv::Mat frame;
            cap >> frame;
            if (frame.empty()) break;

            cv::Mat frame_rgb;
            cv::cvtColor(frame, frame_rgb, cv::COLOR_BGR2RGB);

            matrix<rgb_pixel> img;
            assign_image(img, cv_image<rgb_pixel>(frame_rgb));

            auto faces = detector(img);

            std::vector<matrix<rgb_pixel>> face_chips;

            for (auto face : faces)
            {
                auto shape = sp(img, face);

                matrix<rgb_pixel> face_chip;
                extract_image_chip(img,
                    get_face_chip_details(shape, 150, 0.25),
                    face_chip);

                face_chips.push_back(face_chip);

                cv::rectangle(frame,
                    cv::Point(face.left(), face.top()),
                    cv::Point(face.right(), face.bottom()),
                    cv::Scalar(0, 255, 0), 2);
            }

            if (!face_chips.empty())
            {
                std::vector<matrix<float,0,1>> descriptors = net(face_chips);

                for (size_t i = 0; i < descriptors.size(); ++i)
                {
                    auto& emb = descriptors[i];

                    double raw_area = faces[i].width() * faces[i].height();
                    double area = sqrt(raw_area); // normalization

                    int track_id = match_track(emb);

                    if (track_id == -1)
                    {
                        PersonTrack t;
                        t.id = next_id++;
                        t.areas.push_back(area);
                        t.last_embedding = emb;
                        t.last_seen_frame = frame_count;
                        t.active = true;

                        tracks.push_back(t);
                    }
                    else
                    {
                        for (auto& t : tracks)
                        {
                            if (t.id == track_id)
                            {
                                t.areas.push_back(area);
                                t.last_embedding = emb;
                                t.last_seen_frame = frame_count;
                                t.active = true;
                                break;
                            }
                        }
                    }
                }
            }

            // -------- ENTRY DETECTION --------

            int N = 10;
            double trend_threshold = 1.0;

            for (auto& t : tracks)
            {
                if (frame_count - t.last_seen_frame > N && t.active)
                {
                    double trend = compute_trend(t.areas);

                    if (trend > trend_threshold && t.areas.size() > 5)
                    {
                        on_person_entered(t.id);
                    }

                    t.active = false;
                    t.areas.clear();
                }
            }

            // --------------------------------

            cv::imshow("Face Recognition", frame);

            if (cv::waitKey(1) == 27)
                break;
        }
    }
    catch (std::exception& e)
    {
        cout << "Error: " << e.what() << endl;
    }

    return 0;
}
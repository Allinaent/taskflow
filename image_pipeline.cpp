#include <taskflow/taskflow.hpp>
#include <iostream>
#include <memory>
#include <string>
#include <chrono>
#include <thread>
#include <iomanip>
#include <sstream>
#include <mutex>
#include <algorithm>
#include <vector>

using namespace std::chrono;

std::mutex cout_mutex;

std::string current_time_str() {
    auto now = system_clock::now();
    auto time_t_now = system_clock::to_time_t(now);
    auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t_now), "%H:%M:%S");
    ss << '.' << std::setfill('0') << std::setw(3) << ms.count();
    return ss.str();
}

class Image {
public:
    explicit Image(std::string filename) : filename_(std::move(filename)) {}
    
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    
    Image(Image&&) = default;
    Image& operator=(Image&&) = default;
    
    const std::string& filename() const { return filename_; }
    void set_processed(bool p) { processed_ = p; }
    bool is_processed() const { return processed_; }
    void set_features(const std::string& f) { features_ = f; }
    const std::string& get_features() const { return features_; }
    void set_class(const std::string& c) { class_ = c; }
    const std::string& get_class() const { return class_; }

private:
    std::string filename_;
    std::string features_;
    std::string class_;
    bool processed_ = false;
};

struct TaskTiming {
    std::string name;
    std::thread::id thread_id;
    time_point<system_clock> start;
    time_point<system_clock> end;
};

std::vector<TaskTiming> task_timings;
std::mutex timing_mutex;

void record_task(const std::string& task_name, const std::string& status) {
    std::lock_guard<std::mutex> lock(cout_mutex);
    std::cout << "[" << current_time_str() << "] [Thread " 
              << std::this_thread::get_id() << "] " 
              << task_name << " " << status << "\n";
    
    if (status == "STARTED") {
        std::lock_guard<std::mutex> tlock(timing_mutex);
        task_timings.push_back({task_name, std::this_thread::get_id(), system_clock::now(), {}});
    } else if (status == "FINISHED") {
        std::lock_guard<std::mutex> tlock(timing_mutex);
        for (auto& timing : task_timings) {
            if (timing.name == task_name && timing.end == time_point<system_clock>{}) {
                timing.end = system_clock::now();
                break;
            }
        }
    }
}

int main() {
    std::cout << R"(
========================================
  Image Processing Pipeline with Taskflow
========================================

Dependency Graph (as required):

  [Load Image]
       |
       +------> [Preprocess]
       |            |
       +------> [Feature Extraction]  (must wait for Preprocess too!)
                    |
              [Classification]

Note: Although Feature Extraction follows Load, it also depends
on Preprocess, so it will only start after Preprocess completes.
)" << "\n";

    tf::Executor executor;
    tf::Taskflow taskflow("ImagePipeline");
    
    auto image = std::make_shared<Image>("nature_scene.jpg");
    
    auto load = taskflow.emplace([image]() {
        record_task("Load Image", "STARTED");
        std::this_thread::sleep_for(milliseconds(50));
        record_task("Load Image", "FINISHED");
    }).name("Load Image");
    
    auto preprocess = taskflow.emplace([image]() {
        record_task("Preprocess", "STARTED");
        std::this_thread::sleep_for(milliseconds(100));
        image->set_processed(true);
        record_task("Preprocess", "FINISHED");
    }).name("Preprocess");
    
    auto feature_extract = taskflow.emplace([image]() {
        record_task("Feature Extraction", "STARTED");
        std::this_thread::sleep_for(milliseconds(150));
        image->set_features("edge_histogram_42");
        record_task("Feature Extraction", "FINISHED");
    }).name("Feature Extraction");
    
    auto classify = taskflow.emplace([image]() {
        record_task("Classification", "STARTED");
        std::this_thread::sleep_for(milliseconds(80));
        image->set_class("Landscape");
        record_task("Classification", "FINISHED");
    }).name("Classification");
    
    load.precede(preprocess);
    load.precede(feature_extract);
    preprocess.precede(feature_extract);
    feature_extract.precede(classify);
    
    std::cout << "\nTaskflow DOT format (copy to graphviz to visualize):\n";
    taskflow.dump(std::cout);
    
    std::cout << "\n\n=== Executing Pipeline ===\n\n";
    executor.run(taskflow).wait();
    
    std::cout << "\n=== Task Timing Summary ===\n";
    std::cout << std::string(75, '-') << "\n";
    std::cout << std::left << std::setw(22) << "Task" 
              << std::setw(22) << "Thread ID"
              << "Duration\n";
    std::cout << std::string(75, '-') << "\n";
    
    std::sort(task_timings.begin(), task_timings.end(),
        [](const auto& a, const auto& b) { return a.start < b.start; });
    
    for (const auto& timing : task_timings) {
        auto duration = duration_cast<milliseconds>(timing.end - timing.start);
        std::stringstream ss;
        ss << timing.thread_id;
        std::cout << std::left << std::setw(22) << timing.name 
                  << std::setw(22) << ss.str()
                  << duration.count() << "ms\n";
    }
    
    std::cout << "\n=== Dependency Verification ===\n";
    auto load_end = task_timings[0].end;
    auto preprocess_start = task_timings[1].start;
    auto preprocess_end = task_timings[1].end;
    auto feature_start = task_timings[2].start;
    
    std::cout << "Load ends before Preprocess starts: " 
              << std::boolalpha << (load_end <= preprocess_start) << "\n";
    std::cout << "Preprocess ends before Feature Extraction starts: " 
              << (preprocess_end <= feature_start) << "\n";
    
    std::cout << "\n=== Pipeline Results ===\n";
    std::cout << "Image: " << image->filename() << "\n";
    std::cout << "Preprocessed: " << std::boolalpha << image->is_processed() << "\n";
    std::cout << "Features: " << image->get_features() << "\n";
    std::cout << "Classification: " << image->get_class() << "\n";
    std::cout << "\nPipeline completed successfully!\n";
    
    return 0;
}

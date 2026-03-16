#include <taskflow/taskflow.hpp>
#include <chrono>
#include <memory>
#include <string>
#include <mutex>
#include <iomanip>

std::mutex g_io_mutex;

class Image {
public:
    explicit Image(std::string filename) 
        : filename_(std::move(filename)) {}
    
    const std::string& filename() const { return filename_; }
    
    std::string processed_data;
    std::string features;
    std::string classification_result;

private:
    std::string filename_;
};

struct TaskTiming {
    std::string name;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;
};

class ImagePipeline {
public:
    explicit ImagePipeline(const std::string& filename)
        : image_(std::make_shared<Image>(filename)) {}

    std::shared_ptr<Image> getImage() const { return image_; }

    TaskTiming load_image() {
        TaskTiming timing{"加载图像", std::chrono::steady_clock::now(), {}};
        
        {
            std::lock_guard<std::mutex> lock(g_io_mutex);
            std::cout << "[开始] 加载图像: " << image_->filename() << std::endl;
        }
        
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        
        timing.end = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(g_io_mutex);
            std::cout << "[完成] 加载图像" << std::endl;
        }
        
        return timing;
    }

    TaskTiming preprocess() {
        TaskTiming timing{"预处理", std::chrono::steady_clock::now(), {}};
        
        {
            std::lock_guard<std::mutex> lock(g_io_mutex);
            std::cout << "[开始] 预处理" << std::endl;
        }
        
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        image_->processed_data = "预处理后的数据";
        
        timing.end = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(g_io_mutex);
            std::cout << "[完成] 预处理" << std::endl;
        }
        
        return timing;
    }

    TaskTiming extract_features() {
        TaskTiming timing{"特征提取", std::chrono::steady_clock::now(), {}};
        
        {
            std::lock_guard<std::mutex> lock(g_io_mutex);
            std::cout << "[开始] 特征提取" << std::endl;
        }
        
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        image_->features = "提取的特征向量";
        
        timing.end = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(g_io_mutex);
            std::cout << "[完成] 特征提取" << std::endl;
        }
        
        return timing;
    }

    TaskTiming classify() {
        TaskTiming timing{"分类", std::chrono::steady_clock::now(), {}};
        
        {
            std::lock_guard<std::mutex> lock(g_io_mutex);
            std::cout << "[开始] 分类" << std::endl;
        }
        
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        image_->classification_result = "类别: Cat (置信度: 0.95)";
        
        timing.end = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(g_io_mutex);
            std::cout << "[完成] 分类" << std::endl;
        }
        
        return timing;
    }

private:
    std::shared_ptr<Image> image_;
};

void print_timing_report(const std::vector<TaskTiming>& timings) {
    std::cout << "\n========== 任务执行时间报告 ==========\n";
    std::cout << std::left << std::setw(15) << "任务名称" 
              << std::setw(20) << "开始时间" 
              << std::setw(20) << "结束时间" 
              << std::setw(15) << "耗时" << std::endl;
    std::cout << std::string(70, '-') << std::endl;
    
    auto base_time = timings[0].start;
    
    for (const auto& t : timings) {
        auto start_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            t.start - base_time).count();
        auto end_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            t.end - base_time).count();
        auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            t.end - t.start).count();
        
        std::cout << std::left << std::setw(15) << t.name
                  << std::setw(20) << (std::to_string(start_ms) + " ms")
                  << std::setw(20) << (std::to_string(end_ms) + " ms")
                  << std::setw(15) << (std::to_string(duration_ms) + " ms") << std::endl;
    }
    std::cout << std::string(70, '=') << std::endl;
}

int main() {
    std::cout << "========== 图像处理流水线示例 ==========\n";
    std::cout << "任务依赖图:\n";
    std::cout << "         加载图像\n";
    std::cout << "           /    \\\n";
    std::cout << "          /      \\\n";
    std::cout << "     预处理 ----> 特征提取\n";
    std::cout << "                    |\n";
    std::cout << "                    v\n";
    std::cout << "                  分类\n\n";
    
    tf::Executor executor;
    tf::Taskflow taskflow("图像处理流水线");
    
    ImagePipeline pipeline("test_image.jpg");
    std::vector<TaskTiming> timings(4);
    
    auto load_task = taskflow.emplace([&timings, &pipeline]() {
        timings[0] = pipeline.load_image();
    });
    load_task.name("加载图像");
    
    auto preprocess_task = taskflow.emplace([&timings, &pipeline]() {
        timings[1] = pipeline.preprocess();
    });
    preprocess_task.name("预处理");
    
    auto feature_task = taskflow.emplace([&timings, &pipeline]() {
        timings[2] = pipeline.extract_features();
    });
    feature_task.name("特征提取");
    
    auto classify_task = taskflow.emplace([&timings, &pipeline]() {
        timings[3] = pipeline.classify();
    });
    classify_task.name("分类");
    
    load_task.precede(preprocess_task);
    load_task.precede(feature_task);
    preprocess_task.precede(feature_task);
    feature_task.precede(classify_task);
    
    std::cout << "任务图构建完成，开始执行...\n";
    std::cout << "使用 " << executor.num_workers() << " 个工作线程\n\n";
    
    auto overall_start = std::chrono::steady_clock::now();
    executor.run(taskflow).wait();
    auto overall_end = std::chrono::steady_clock::now();
    
    std::cout << "\n========== 执行结果 ==========\n";
    auto image = pipeline.getImage();
    std::cout << "图像文件: " << image->filename() << std::endl;
    std::cout << "分类结果: " << image->classification_result << std::endl;
    
    print_timing_report(timings);
    
    auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        overall_end - overall_start).count();
    std::cout << "\n总执行时间: " << total_ms << " ms\n";
    
    std::cout << "\n预期串行时间: " << (50 + 100 + 150 + 80) << " ms\n";
    std::cout << "实际并行时间: " << total_ms << " ms\n";
    std::cout << "加速效果: " << std::fixed << std::setprecision(2) 
              << (380.0 / total_ms) << "x\n";
    
    return 0;
}

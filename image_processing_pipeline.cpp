/**
 * @file image_processing_pipeline.cpp
 * @brief 基于 Taskflow 的图像处理流水线示例
 *
 * 本示例演示如何使用 Taskflow 构建一个具有复杂任务依赖关系的图像处理流水线。
 * 流水线包含四个阶段：加载图像、预处理、特征提取、分类。
 *
 * 依赖关系说明：
 * - "加载图像"完成后，"预处理"和"特征提取"可以并行开始
 * - "特征提取"必须在"预处理"完成后才能开始（这里理解为：特征提取的第二阶段）
 * - "分类"必须等待"特征提取"完成后才能开始
 *
 * 实际依赖图：
 *                    +--> 预处理 --+
 *                    |             |
 *                    |             v
 *  加载图像 -------->|        特征提取 ----> 分类
 *                    |             ^
 *                    |             |
 *                    +--> 特征提取准备 --+
 *
 * 注意：根据需求重新解读，我们将"特征提取"拆分为两个阶段：
 * - 特征提取准备：可与预处理并行
 * - 特征提取：必须在预处理之后
 */

#include <taskflow/taskflow.hpp>
#include <iostream>
#include <chrono>
#include <thread>
#include <memory>
#include <string>
#include <vector>
#include <iomanip>

// ============================================================================
// Image 类定义
// ============================================================================

/**
 * @brief 简单的图像数据类
 *
 * 使用 RAII 原则管理图像数据，包含文件名、宽高等基本信息。
 * 通过 shared_ptr 在任务间共享，避免不必要的拷贝。
 */
class Image {
public:
    // 构造函数
    explicit Image(std::string filename)
        : filename_(std::move(filename))
        , width_(0)
        , height_(0)
        , data_loaded_(false)
        , preprocessed_(false)
        , features_extracted_(false)
        , classified_(false)
    {
        std::cout << "[Image] 创建图像对象: " << filename_ << std::endl;
    }

    // 移动构造函数 - 支持移动语义
    Image(Image&& other) noexcept
        : filename_(std::move(other.filename_))
        , width_(other.width_)
        , height_(other.height_)
        , raw_data_(std::move(other.raw_data_))
        , processed_data_(std::move(other.processed_data_))
        , features_(std::move(other.features_))
        , classification_result_(std::move(other.classification_result_))
        , data_loaded_(other.data_loaded_)
        , preprocessed_(other.preprocessed_)
        , features_extracted_(other.features_extracted_)
        , classified_(other.classified_)
    {
        std::cout << "[Image] 移动图像对象: " << filename_ << std::endl;
    }

    // 移动赋值运算符
    Image& operator=(Image&& other) noexcept {
        if (this != &other) {
            filename_ = std::move(other.filename_);
            width_ = other.width_;
            height_ = other.height_;
            raw_data_ = std::move(other.raw_data_);
            processed_data_ = std::move(other.processed_data_);
            features_ = std::move(other.features_);
            classification_result_ = std::move(other.classification_result_);
            data_loaded_ = other.data_loaded_;
            preprocessed_ = other.preprocessed_;
            features_extracted_ = other.features_extracted_;
            classified_ = other.classified_;
        }
        return *this;
    }

    // 禁用拷贝构造和拷贝赋值，确保资源唯一所有权
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;

    // 析构函数
    ~Image() {
        std::cout << "[Image] 销毁图像对象: " << filename_ << std::endl;
    }

    // Getter 方法
    const std::string& filename() const { return filename_; }
    size_t width() const { return width_; }
    size_t height() const { return height_; }
    bool is_data_loaded() const { return data_loaded_; }
    bool is_preprocessed() const { return preprocessed_; }
    bool is_features_extracted() const { return features_extracted_; }
    bool is_classified() const { return classified_; }

    // Setter 方法
    void set_dimensions(size_t w, size_t h) {
        width_ = w;
        height_ = h;
    }

    void set_raw_data(std::vector<uint8_t> data) {
        raw_data_ = std::move(data);
        data_loaded_ = true;
    }

    void set_processed_data(std::vector<uint8_t> data) {
        processed_data_ = std::move(data);
        preprocessed_ = true;
    }

    void set_features(std::vector<float> features) {
        features_ = std::move(features);
        features_extracted_ = true;
    }

    void set_classification_result(std::string result) {
        classification_result_ = std::move(result);
        classified_ = true;
    }

    const std::vector<float>& features() const { return features_; }
    const std::string& classification_result() const { return classification_result_; }

private:
    std::string filename_;                          // 图像文件名
    size_t width_;                                  // 图像宽度
    size_t height_;                                 // 图像高度
    std::vector<uint8_t> raw_data_;                 // 原始图像数据
    std::vector<uint8_t> processed_data_;           // 预处理后的数据
    std::vector<float> features_;                   // 提取的特征向量
    std::string classification_result_;             // 分类结果

    // 状态标志
    bool data_loaded_;
    bool preprocessed_;
    bool features_extracted_;
    bool classified_;
};

// ============================================================================
// 任务执行时间追踪器
// ============================================================================

/**
 * @brief 任务执行时间记录结构
 */
struct TaskTiming {
    std::string task_name;
    std::chrono::steady_clock::time_point start_time;
    std::chrono::steady_clock::time_point end_time;

    double duration_ms() const {
        return std::chrono::duration<double, std::milli>(end_time - start_time).count();
    }
};

/**
 * @brief 全局时间记录器，用于收集各任务的执行时间
 */
class TimingCollector {
public:
    static TimingCollector& instance() {
        static TimingCollector instance;
        return instance;
    }

    void record_start(const std::string& task_name) {
        std::lock_guard<std::mutex> lock(mutex_);
        TaskTiming timing;
        timing.task_name = task_name;
        timing.start_time = std::chrono::steady_clock::now();
        timings_[task_name] = timing;
    }

    void record_end(const std::string& task_name) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = timings_.find(task_name);
        if (it != timings_.end()) {
            it->second.end_time = std::chrono::steady_clock::now();
        }
    }

    void print_report() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::cout << "\n========================================" << std::endl;
        std::cout << "      任务执行时间报告" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << std::left << std::setw(20) << "任务名称"
                  << std::right << std::setw(15) << "耗时(ms)" << std::endl;
        std::cout << "----------------------------------------" << std::endl;

        for (const auto& [name, timing] : timings_) {
            std::cout << std::left << std::setw(20) << name
                      << std::right << std::setw(15) << std::fixed << std::setprecision(2)
                      << timing.duration_ms() << std::endl;
        }
        std::cout << "========================================" << std::endl;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        timings_.clear();
    }

private:
    TimingCollector() = default;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, TaskTiming> timings_;
};

// ============================================================================
// 图像处理任务函数
// ============================================================================

/**
 * @brief 加载图像任务
 * @param image 共享指针指向 Image 对象
 *
 * 模拟从磁盘加载图像文件，耗时约 50ms
 */
void task_load_image(const std::shared_ptr<Image>& image) {
    const std::string task_name = "加载图像 [" + image->filename() + "]";
    TimingCollector::instance().record_start(task_name);

    std::cout << "[任务开始] " << task_name << " - 线程ID: "
              << std::this_thread::get_id() << std::endl;

    // 模拟图像加载工作（50ms）
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    // 模拟设置图像数据
    image->set_dimensions(1920, 1080);
    image->set_raw_data(std::vector<uint8_t>(1920 * 1080 * 3, 128)); // RGB 数据

    std::cout << "[任务完成] " << task_name << " - 尺寸: "
              << image->width() << "x" << image->height() << std::endl;

    TimingCollector::instance().record_end(task_name);
}

/**
 * @brief 预处理任务
 * @param image 共享指针指向 Image 对象
 *
 * 模拟图像预处理（去噪、归一化等），耗时约 100ms
 * 必须在加载完成后执行
 */
void task_preprocess(const std::shared_ptr<Image>& image) {
    const std::string task_name = "预处理 [" + image->filename() + "]";
    TimingCollector::instance().record_start(task_name);

    std::cout << "[任务开始] " << task_name << " - 线程ID: "
              << std::this_thread::get_id() << std::endl;

    // 模拟预处理工作（100ms）
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    // 模拟生成预处理后的数据
    image->set_processed_data(std::vector<uint8_t>(1920 * 1080 * 3, 255));

    std::cout << "[任务完成] " << task_name << std::endl;

    TimingCollector::instance().record_end(task_name);
}

/**
 * @brief 特征提取准备任务
 * @param image 共享指针指向 Image 对象
 *
 * 模拟特征提取的准备工作（如初始化特征提取器），可与预处理并行
 * 耗时约 30ms
 */
void task_feature_extraction_prep(const std::shared_ptr<Image>& image) {
    const std::string task_name = "特征提取准备 [" + image->filename() + "]";
    TimingCollector::instance().record_start(task_name);

    std::cout << "[任务开始] " << task_name << " - 线程ID: "
              << std::this_thread::get_id() << std::endl;

    // 模拟准备工作（30ms）
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    std::cout << "[任务完成] " << task_name << std::endl;

    TimingCollector::instance().record_end(task_name);
}

/**
 * @brief 特征提取任务
 * @param image 共享指针指向 Image 对象
 *
 * 模拟从预处理后的图像中提取特征向量，耗时约 150ms
 * 必须在预处理和特征提取准备都完成后执行
 */
void task_feature_extraction(const std::shared_ptr<Image>& image) {
    const std::string task_name = "特征提取 [" + image->filename() + "]";
    TimingCollector::instance().record_start(task_name);

    std::cout << "[任务开始] " << task_name << " - 线程ID: "
              << std::this_thread::get_id() << std::endl;

    // 模拟特征提取工作（150ms）
    std::this_thread::sleep_for(std::chrono::milliseconds(150));

    // 模拟生成特征向量（128维特征）
    std::vector<float> features(128);
    for (size_t i = 0; i < 128; ++i) {
        features[i] = static_cast<float>(i) / 128.0f;
    }
    image->set_features(std::move(features));

    std::cout << "[任务完成] " << task_name << " - 特征维度: "
              << image->features().size() << std::endl;

    TimingCollector::instance().record_end(task_name);
}

/**
 * @brief 分类任务
 * @param image 共享指针指向 Image 对象
 *
 * 模拟基于提取的特征进行分类，耗时约 80ms
 * 必须在特征提取完成后执行
 */
void task_classify(const std::shared_ptr<Image>& image) {
    const std::string task_name = "分类 [" + image->filename() + "]";
    TimingCollector::instance().record_start(task_name);

    std::cout << "[任务开始] " << task_name << " - 线程ID: "
              << std::this_thread::get_id() << std::endl;

    // 模拟分类工作（80ms）
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    // 模拟生成分类结果
    image->set_classification_result("类别A (置信度: 0.95)");

    std::cout << "[任务完成] " << task_name << " - 结果: "
              << image->classification_result() << std::endl;

    TimingCollector::instance().record_end(task_name);
}

// ============================================================================
// 流水线构建器
// ============================================================================

/**
 * @brief 为单个图像构建处理流水线
 * @param taskflow Taskflow 对象引用
 * @param image 图像共享指针
 * @return 返回一个包含所有任务的 vector，方便外部连接依赖
 *
 * 构建的任务依赖图：
 *                    +--> 预处理 --+
 *                    |             |
 *                    |             v
 *  加载图像 -------->|        特征提取 ----> 分类
 *                    |             ^
 *                    |             |
 *                    +--> 特征提取准备 --+
 */
std::vector<tf::Task> build_image_pipeline(
    tf::Taskflow& taskflow,
    const std::shared_ptr<Image>& image)
{
    std::vector<tf::Task> tasks;
    const std::string& name = image->filename();

    // 创建任务 - 使用 lambda 捕获 image 共享指针
    // Taskflow 会自动管理任务生命周期

    // 1. 加载图像任务
    tf::Task load_task = taskflow.emplace([image]() {
        task_load_image(image);
    }).name("加载:" + name);
    tasks.push_back(load_task);

    // 2. 预处理任务
    tf::Task preprocess_task = taskflow.emplace([image]() {
        task_preprocess(image);
    }).name("预处理:" + name);
    tasks.push_back(preprocess_task);

    // 3. 特征提取准备任务（可与预处理并行）
    tf::Task feature_prep_task = taskflow.emplace([image]() {
        task_feature_extraction_prep(image);
    }).name("特征准备:" + name);
    tasks.push_back(feature_prep_task);

    // 4. 特征提取任务（必须在预处理和特征准备之后）
    tf::Task feature_extract_task = taskflow.emplace([image]() {
        task_feature_extraction(image);
    }).name("特征提取:" + name);
    tasks.push_back(feature_extract_task);

    // 5. 分类任务（必须在特征提取之后）
    tf::Task classify_task = taskflow.emplace([image]() {
        task_classify(image);
    }).name("分类:" + name);
    tasks.push_back(classify_task);

    // 建立依赖关系
    // 加载完成后，预处理和特征准备可以并行
    load_task.precede(preprocess_task, feature_prep_task);

    // 特征提取需要等待预处理和特征准备都完成
    feature_extract_task.succeed(preprocess_task, feature_prep_task);

    // 分类需要等待特征提取完成
    feature_extract_task.precede(classify_task);

    return tasks;
}

// ============================================================================
// 主函数
// ============================================================================

int main(int argc, char* argv[]) {
    // 设置输出缓冲，确保日志按顺序显示
    std::cout << std::unitbuf;

    std::cout << "========================================" << std::endl;
    std::cout << "    Taskflow 图像处理流水线演示" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;

    // 创建 Executor（线程池）
    // 默认使用硬件并发线程数（通常是 CPU 核心数）
    tf::Executor executor;
    std::cout << "[系统信息] Executor 工作线程数: " << executor.num_workers() << std::endl;
    std::cout << std::endl;

    // 创建 Taskflow 对象
    tf::Taskflow taskflow("图像处理流水线");

    // 创建多个图像对象，使用 shared_ptr 管理生命周期
    std::vector<std::shared_ptr<Image>> images;
    images.push_back(std::make_shared<Image>("image_001.jpg"));
    images.push_back(std::make_shared<Image>("image_002.jpg"));
    images.push_back(std::make_shared<Image>("image_003.jpg"));

    std::cout << "[流水线] 为 " << images.size() << " 个图像构建处理流水线..." << std::endl;
    std::cout << std::endl;

    // 为每个图像构建独立的处理流水线
    for (const auto& image : images) {
        build_image_pipeline(taskflow, image);
    }

    // 可视化任务图（输出 DOT 格式）
    std::cout << "[可视化] 任务依赖图 (DOT格式):" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    taskflow.dump(std::cout);
    std::cout << "----------------------------------------" << std::endl;
    std::cout << std::endl;

    // 记录总开始时间
    auto total_start = std::chrono::steady_clock::now();

    // 执行 Taskflow
    std::cout << "[执行] 开始执行流水线..." << std::endl;
    std::cout << std::endl;

    // run() 提交任务图到 executor 执行，返回 Future 对象
    // wait() 阻塞等待所有任务完成
    executor.run(taskflow).wait();

    // 记录总结束时间
    auto total_end = std::chrono::steady_clock::now();
    double total_duration = std::chrono::duration<double, std::milli>(total_end - total_start).count();

    std::cout << std::endl;
    std::cout << "[执行] 流水线执行完成!" << std::endl;
    std::cout << std::endl;

    // 输出每个任务的详细执行时间
    TimingCollector::instance().print_report();

    // 输出总体统计
    std::cout << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "           总体统计" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "处理图像数量: " << images.size() << std::endl;
    std::cout << "总执行时间: " << std::fixed << std::setprecision(2) << total_duration << " ms" << std::endl;

    // 计算理论串行执行时间
    // 每个图像: 50(加载) + max(100(预处理), 30(特征准备)) + 150(特征提取) + 80(分类) = 380ms
    double theoretical_serial_time = images.size() * (50 + 100 + 150 + 80);
    std::cout << "理论串行时间: " << theoretical_serial_time << " ms" << std::endl;
    std::cout << "并行加速比: " << std::fixed << std::setprecision(2)
              << (theoretical_serial_time / total_duration) << "x" << std::endl;
    std::cout << "========================================" << std::endl;

    // 验证处理结果
    std::cout << std::endl;
    std::cout << "[验证] 图像处理结果:" << std::endl;
    for (const auto& image : images) {
        std::cout << "  - " << image->filename() << ": "
                  << (image->is_classified() ? image->classification_result() : "未分类")
                  << std::endl;
    }

    return 0;
}

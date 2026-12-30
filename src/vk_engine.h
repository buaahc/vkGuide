// vulkan_guide.h : Include file for standard system include files,
// or project specific include files.
//> intro
#pragma once

#include <unordered_map>
#include <filesystem>
#include <vk_types.h>
#include "vk_descriptors.h"
#include "vk_loader.h"

constexpr unsigned int FRAME_OVERLAP = 2;
//删除队列
struct DeletionQueue
{
	std::deque<std::function<void()>> deletors;

	void push_function(std::function<void()>&& function) {
		deletors.push_back(function);
	}

	void flush() {
		// reverse iterate the deletion queue to execute all the functions
		for (auto it = deletors.rbegin(); it != deletors.rend(); it++) {
			(*it)(); //call functors
		}
		deletors.clear();
	}
};

struct FrameData {

	VkCommandPool _commandPool = VK_NULL_HANDLE;
	VkCommandBuffer _mainCommandBuffer = VK_NULL_HANDLE;

	VkSemaphore _swapchainSemaphore = VK_NULL_HANDLE, _renderSemaphore = VK_NULL_HANDLE;
	VkFence _renderFence = VK_NULL_HANDLE;

	//每一帧需要删除的对象
	DeletionQueue _deletionQueue;

	DescriptorAllocatorGrowable _frameDescriptors;
};

struct ComputePushConstants {
	glm::vec4 data1;
	glm::vec4 data2;
	glm::vec4 data3;
	glm::vec4 data4;
};

struct ComputeEffect {
	const char* _name;

	VkPipeline _pipeline;
	VkPipelineLayout _layout;

	ComputePushConstants _data;
};

struct GLTFMetallic_Roughness {
	MaterialPipeline opaquePipeline;
	MaterialPipeline transparentPipeline;

	VkDescriptorSetLayout materialLayout;

	struct MaterialConstants {
		glm::vec4 colorFactors;
		glm::vec4 metal_rough_factors;
		//padding, we need it anyway for uniform buffers
		glm::vec4 extra[14];
	};

	struct MaterialResources {
		AllocatedImage colorImage;
		VkSampler colorSampler;
		AllocatedImage metalRoughImage;
		VkSampler metalRoughSampler;
		VkBuffer dataBuffer;
		uint32_t dataBufferOffset;
	};

	DescriptorWriter writer;

	void build_pipelines(VulkanEngine* engine);
	void clear_resources(VkDevice device);

	MaterialInstance write_material(VkDevice device, MaterialPass pass, const MaterialResources& resources, DescriptorAllocatorGrowable& descriptorAllocator);
};

class VulkanEngine {
public:

	struct SDL_Window* _window{ nullptr };
	bool _isInitialized{ false };
	int _frameNumber {0};
	bool stop_rendering{ false };
	VkExtent2D _windowExtent{ 1700 , 900 };

	FrameData _frames[FRAME_OVERLAP];
	FrameData& get_current_frame() { return _frames[_frameNumber % FRAME_OVERLAP]; };

	//绘制队列族
	uint32_t _graphicsQueueFamily;
	//绘制队列句柄
	VkQueue _graphicsQueue = VK_NULL_HANDLE;

	//引擎销毁时需要删除的对象
	DeletionQueue _mainDeletionQueue;

	//vulkan对象内存分配器
	VmaAllocator _allocator;

	//draw resources
	AllocatedImage _drawImage;
	AllocatedImage _depthImage;

	VkExtent2D _drawExtent;
	float _renderScale = 1.f;
public:
	static VulkanEngine& Get();

	//initializes everything in the engine
	void init();

	//shuts down the engine
	void cleanup();

	//draw loop
	void draw();

	//run main loop
	void run();

	void drawUI();

	VkDevice getLogicDevice();
	VkDescriptorSetLayout getGpuSceneDataDescriptorLayout();
	VkDescriptorSetLayout getSingleImageDescriptorLayout();
private:
	VkInstance _instance = VK_NULL_HANDLE;// Vulkan library handle
	VkDebugUtilsMessengerEXT _debug_messenger = VK_NULL_HANDLE;// Vulkan debug output handle
	VkPhysicalDevice _physicalDevice = VK_NULL_HANDLE;// GPU chosen as the default device
	VkDevice _logicDevice = VK_NULL_HANDLE; // Vulkan device for commands
	VkSurfaceKHR _surface = VK_NULL_HANDLE;// Vulkan window surface

	bool _resize_requested = false;

	VkSwapchainKHR _swapchain;
	VkFormat _swapchainImageFormat;

	std::vector<VkImage> _swapchainImages;
	std::vector<VkImageView> _swapchainImageViews;
	VkExtent2D _swapchainExtent;

	//描述符集相关
	DescriptorAllocator _globalDescriptorAllocator;
	VkDescriptorSetLayout _drawImageDescriptorLayout;
	VkDescriptorSet _drawImageDescriptorSet;
	
	//immediate submit structures
	VkFence _immFence;
	VkCommandBuffer _immCommandBuffer;
	VkCommandPool _immCommandPool;

	std::vector<ComputeEffect> _backgroundEffects;
	int _currentBackgroundEffect{ 0 };

	//计算管线
	VkPipeline _gradientPipeline;
	VkPipelineLayout _gradientPipelineLayout;

	//图形管线
	VkPipelineLayout _trianglePipelineLayout;
	VkPipeline _trianglePipeline;

	VkPipelineLayout _meshPipelineLayout;
	VkPipeline _meshPipeline;

	GPUMeshBuffers _rectangle;

	//一个gltf有多个mesh，std::shared_ptr<MeshAsset>
	//一个mesh（MeshAsset）有多个图元
	std::vector<std::shared_ptr<MeshAsset>> _testMeshes;

	GPUSceneData _sceneData;
	VkDescriptorSetLayout _gpuSceneDataDescriptorLayout;

	VkDescriptorSetLayout _singleImageDescriptorLayout;

	AllocatedImage _whiteImage;
	AllocatedImage _blackImage;
	AllocatedImage _greyImage;
	AllocatedImage _errorCheckerboardImage;

	VkSampler _defaultSamplerLinear;
	VkSampler _defaultSamplerNearest;

private:
	void init_vulkan();

	void init_swapchain();

	void init_commands();
	void init_sync_structures();
	void init_descriptors();

	void init_pipelines();
	
	void init_triangle_pipeline();
	void init_mesh_pipeline();
	void init_background_pipelines();
	
	void init_imgui();
	void init_default_data();

	void create_swapchain(uint32_t width, uint32_t height);
	void destroy_swapchain();
	void resize_swapchain();

	void create_drawImage();//可以理解为颜色缓冲区
	void create_depthImage();//深度缓冲区

	void recordComputeCommandBuffer(VkCommandBuffer cmd, uint32_t swapchainImageIndex);
	void recordGeomtryCommandBuffer(VkCommandBuffer cmd, uint32_t swapchainImageIndex);
	
	//immediate submit structures
	void immediate_submit(std::function<void(VkCommandBuffer cmd)>&& function);

	//glClear
	void draw_background(VkCommandBuffer cmd);
	void draw_computeBackground(VkCommandBuffer cmd);
	void draw_geometry(VkCommandBuffer cmd);

	void draw_imgui(VkCommandBuffer cmd, VkImageView targetImageView);
	void ImguiFrame();

	//vulkanBuffer
	AllocatedBuffer create_buffer(size_t allocSize, VkBufferUsageFlags usage, VmaMemoryUsage memoryUsage);
	void destroy_buffer(const AllocatedBuffer& buffer);

public:
	GPUMeshBuffers uploadMesh(std::span<uint32_t> indices, std::span<Vertex> vertices);

	AllocatedImage create_image(VkExtent3D size, VkFormat format, VkImageUsageFlags usage, bool mipmapped = false);
	AllocatedImage create_image(void* data, VkExtent3D size, VkFormat format, VkImageUsageFlags usage, bool mipmapped = false);
	void destroy_image(const AllocatedImage& img);
};
//< intro


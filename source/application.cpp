#include "application.hpp"
#include "graphics_internal.hpp"
#include <imgui.h>
#include <cmath>
#include <cstring>
#include <vk_mem_alloc.h>
#include <fstream>
#include <stdexcept>
#include <array>
#include <string>
#include <vector>
#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace application {

glm::vec3 cameraPos   = {0.0f, 2.5f, 8.5f};
float cameraYaw       = -90.0f;
float cameraPitch     = -15.0f;
float cameraFov       = 45.0f;

glm::vec3 dirLightDir       = {-0.5f, -1.0f, -0.5f};
glm::vec3 dirLightColor     = {1.0f, 1.0f, 1.0f};
float dirLightIntensity     = 1.0f;

glm::vec3 ambientColor      = {0.1f, 0.1f, 0.15f};

bool enableDirLight = true;
bool enableAmbient  = true;

float shadowOrthoSize     = 10.0f;
float depthBiasConstant   = 1.25f;
float depthBiasSlope      = 1.75f;
bool enableDirShadow      = true;
bool enableSpotShadow     = true;

glm::vec3 matAlbedo    = {1.0f, 1.0f, 1.0f};
glm::vec3 matSpecular  = {1.0f, 1.0f, 1.0f};
float matShininess     = 64.0f;

struct ObjectData {
    glm::vec3 position;
    glm::vec3 rotation;
    glm::vec3 scale;
    int materialIndex;
    bool nonTrivial;
    int meshType;
};
std::vector<ObjectData> sceneObjects;

struct PointLightCPU {
    glm::vec3 position;
    glm::vec3 color;
    float intensity;
};

struct SpotLightCPU {
    glm::vec3 position;
    glm::vec3 direction;
    glm::vec3 color;
    float intensity;
    float innerAngle;
    float outerAngle;
};

std::vector<PointLightCPU> pointLights;
std::vector<SpotLightCPU> spotLights;

bool showLightMarkers = true;
bool showSpotCones    = true;

struct alignas(16) GPUPrivatePointLight {
    glm::vec4 position;
    glm::vec4 color;
};

struct alignas(16) GPUPrivateSpotLight {
    glm::vec4 position;
    glm::vec4 direction;
    glm::vec4 color;
};

struct alignas(16) SceneUBO {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 dirLightSpaceMatrix;
    glm::mat4 spotLightSpaceMatrix;
    glm::vec4 viewPos;
    glm::vec4 ambientColor;
    glm::vec4 dirLightDir;
    glm::vec4 dirLightColor;
    int pointLightCount;
    int spotLightCount;
    int enableDirShadow;
    int enableSpotShadow;
};

struct alignas(16) ObjectUBO {
    glm::mat4 model;
    glm::vec4 albedo;
    glm::vec4 specular;
};

struct PushConstantMarker {
    glm::mat4 mvp;
    glm::vec4 color;
};

struct LitPushConstantData {
    float time;
    int nonTrivialSampling;
};

struct ShadowPushConstantData {
    glm::mat4 lightMVP;
};

struct VulkanTexture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView imageView = VK_NULL_HANDLE;
};

struct Material {
    std::string name;
    VulkanTexture albedo;
    VulkanTexture specular;
    VulkanTexture emissive;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
};

std::vector<Material> loadedMaterials;
VkSampler globalTextureSampler = VK_NULL_HANDLE;
VulkanTexture defaultBlackTexture;

const uint32_t SHADOW_MAP_SIZE = 2048;
VulkanTexture dirShadowMap;
VulkanTexture spotShadowMap;
VkSampler shadowSampler = VK_NULL_HANDLE;
VkPipelineLayout shadowPipelineLayout = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;

const uint32_t MAX_LIGHTS_CAPACITY = 64;

std::vector<Vertex> sphereVertices;
std::vector<uint32_t> sphereIndices;
VkBuffer vertexBuffer;
VmaAllocation vertexBufferAllocation;
VkBuffer indexBuffer;
VmaAllocation indexBufferAllocation;

std::vector<Vertex> cubeVertices;
std::vector<uint32_t> cubeIndices;
VkBuffer cubeVertexBuffer;
VmaAllocation cubeVertexBufferAllocation;
VkBuffer cubeIndexBuffer;
VmaAllocation cubeIndexBufferAllocation;

VkBuffer coneLineBuffer;
VmaAllocation coneLineBufferAllocation;
void* coneLineMappedData = nullptr;
uint32_t coneLineVertexCount = 0;

VkBuffer sceneBuffer;
VmaAllocation sceneBufferAllocation;
void* sceneMappedData = nullptr;

VkBuffer dynamicObjectBuffer;
VmaAllocation dynamicObjectBufferAllocation;
void* dynamicObjectMappedData = nullptr;
size_t dynamicUboAlignment = 0;

VkBuffer pointLightSSBO;
VmaAllocation pointLightSSBOAllocation;
void* pointLightSSBOMappedData = nullptr;

VkBuffer spotLightSSBO;
VmaAllocation spotLightSSBOAllocation;
void* spotLightSSBOMappedData = nullptr;

VkDescriptorSetLayout sceneSetLayout;
VkDescriptorSetLayout dynamicObjectSetLayout;
VkDescriptorSetLayout materialSetLayout;
VkDescriptorPool descriptorPool;

VkDescriptorSet sceneDescriptorSet;
VkDescriptorSet dynamicObjectDescriptorSet;

VkPipelineLayout litPipelineLayout;
VkPipeline litPipeline;
VkCommandPool oneTimeCommandPool = VK_NULL_HANDLE;
VkPipelineLayout unlitPipelineLayout;
VkPipeline unlitMeshPipeline;
VkPipeline unlitLinePipeline;

double accumulatedAppTime = 0.0;

VkCommandBuffer beginSingleTimeCommands() {
    VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandPool = oneTimeCommandPool;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer commandBuffer;
    vkAllocateCommandBuffers(graphics::internal::context.device, &allocInfo, &commandBuffer);
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(commandBuffer, &beginInfo);
    return commandBuffer;
}

void endSingleTimeCommands(VkCommandBuffer commandBuffer) {
    vkEndCommandBuffer(commandBuffer);
    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    vkQueueSubmit(graphics::internal::context.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(graphics::internal::context.graphics_queue);
    vkFreeCommandBuffers(graphics::internal::context.device, oneTimeCommandPool, 1, &commandBuffer);
}

void createDeviceLocalBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data, VkBuffer& dstBuffer, VmaAllocation& dstAllocation) {
    VkBuffer stagingBuffer;
    VmaAllocation stagingAllocation;
    VkBufferCreateInfo stagingBufferInfo{};
    stagingBufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    stagingBufferInfo.size = size;
    stagingBufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo stagingAllocInfo{};
    stagingAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    stagingAllocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo stagingResult;
    vmaCreateBuffer(graphics::internal::context.allocator, &stagingBufferInfo, &stagingAllocInfo, &stagingBuffer, &stagingAllocation, &stagingResult);
    memcpy(stagingResult.pMappedData, data, (size_t)size);

    VkBufferCreateInfo dstBufferInfo{};
    dstBufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    dstBufferInfo.size = size;
    dstBufferInfo.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    dstBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo dstAllocInfo{};
    dstAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateBuffer(graphics::internal::context.allocator, &dstBufferInfo, &dstAllocInfo, &dstBuffer, &dstAllocation, nullptr);

    VkCommandBuffer cmd = beginSingleTimeCommands();
    VkBufferCopy copyRegion{};
    copyRegion.size = size;
    vkCmdCopyBuffer(cmd, stagingBuffer, dstBuffer, 1, &copyRegion);
    endSingleTimeCommands(cmd);

    vmaDestroyBuffer(graphics::internal::context.allocator, stagingBuffer, stagingAllocation);
}

void* createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer, VmaAllocation& allocation, void* data = nullptr) {
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo allocResultInfo;
    vmaCreateBuffer(graphics::internal::context.allocator, &bufferInfo, &allocInfo, &buffer, &allocation, &allocResultInfo);

    if (data != nullptr && allocResultInfo.pMappedData != nullptr) {
        memcpy(allocResultInfo.pMappedData, data, (size_t)size);
    }
    return allocResultInfo.pMappedData;
}

VulkanTexture createShadowMapTexture(uint32_t width, uint32_t height) {
    VulkanTexture tex;
    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent = {width, height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.format = VK_FORMAT_D32_SFLOAT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateImage(graphics::internal::context.allocator, &imageInfo, &allocInfo, &tex.image, &tex.allocation, nullptr);

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = tex.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_D32_SFLOAT;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;
    vkCreateImageView(graphics::internal::context.device, &viewInfo, nullptr, &tex.imageView);

    VkCommandBuffer cmd = beginSingleTimeCommands();
    VkImageMemoryBarrier initBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    initBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    initBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    initBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initBarrier.image = tex.image;
    initBarrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    initBarrier.srcAccessMask = 0;
    initBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &initBarrier);
    endSingleTimeCommands(cmd);

    return tex;
}

void transitionImageLayout(VkImage image, VkFormat format, VkImageLayout oldLayout, VkImageLayout newLayout) {
    VkCommandBuffer cmd = beginSingleTimeCommands();
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    VkPipelineStageFlags srcStage;
    VkPipelineStageFlags dstStage;
    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    } else {
        throw std::invalid_argument("Unsupported layout transition!");
    }
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    endSingleTimeCommands(cmd);
}

VulkanTexture createTextureFromPixels(const void* pixels, int width, int height, VkFormat format) {
    VulkanTexture tex;
    VkDeviceSize imageSize = width * height * 4;
    VkBuffer stagingBuffer;
    VmaAllocation stagingAlloc;
    void* mapped = createBuffer(imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stagingBuffer, stagingAlloc);
    memcpy(mapped, pixels, (size_t)imageSize);

    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent.width = (uint32_t)width;
    imageInfo.extent.height = (uint32_t)height;
    imageInfo.extent.depth = 1;
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.format = format;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateImage(graphics::internal::context.allocator, &imageInfo, &allocInfo, &tex.image, &tex.allocation, nullptr);

    transitionImageLayout(tex.image, format, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkCommandBuffer cmd = beginSingleTimeCommands();
    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {(uint32_t)width, (uint32_t)height, 1};
    vkCmdCopyBufferToImage(cmd, stagingBuffer, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    endSingleTimeCommands(cmd);

    transitionImageLayout(tex.image, format, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    vmaDestroyBuffer(graphics::internal::context.allocator, stagingBuffer, stagingAlloc);

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = tex.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;
    vkCreateImageView(graphics::internal::context.device, &viewInfo, nullptr, &tex.imageView);

    return tex;
}

VulkanTexture loadTextureFromFile(const std::string& filepath) {
    int w, h, channels;
    stbi_uc* pixels = stbi_load(filepath.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels) {
        std::string fallback = "../" + filepath;
        pixels = stbi_load(fallback.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    }
    if (!pixels) {
        uint32_t pink = 0xFFFF00FF;
        return createTextureFromPixels(&pink, 1, 1, VK_FORMAT_R8G8B8A8_UNORM);
    }
    VulkanTexture tex = createTextureFromPixels(pixels, w, h, VK_FORMAT_R8G8B8A8_UNORM);
    stbi_image_free(pixels);
    return tex;
}

VulkanTexture generateProceduralCheckerboard(int width, int height, uint32_t colorA, uint32_t colorB) {
    std::vector<uint32_t> pixels(width * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            bool check = ((x / 16) + (y / 16)) % 2 == 0;
            pixels[y * width + x] = check ? colorA : colorB;
        }
    }
    return createTextureFromPixels(pixels.data(), width, height, VK_FORMAT_R8G8B8A8_UNORM);
}

void generateSphere(float radius, int sectorCount, int stackCount) {
    sphereVertices.clear();
    sphereIndices.clear();

    float sectorStep = 2.0f * M_PI / sectorCount;
    float stackStep = M_PI / stackCount;

    for (int i = 0; i <= stackCount; ++i) {
        float stackAngle = M_PI / 2.0f - i * stackStep;
        float y = radius * sinf(stackAngle);
        float xy = radius * cosf(stackAngle);

        float v = (float)i / (float)stackCount;

        for (int j = 0; j <= sectorCount; ++j) {
            float sectorAngle = j * sectorStep;
            float x = xy * cosf(sectorAngle);
            float z = xy * sinf(sectorAngle);

            glm::vec3 pos = {x, y, z};
            glm::vec3 norm = glm::normalize(pos);

            float u = (float)j / (float)sectorCount;

            sphereVertices.push_back({pos, norm, {u, v}});
        }
    }

    for (int i = 0; i < stackCount; ++i) {
        int k1 = i * (sectorCount + 1);
        int k2 = k1 + sectorCount + 1;

        for (int j = 0; j < sectorCount; ++j, ++k1, ++k2) {
            if (i != 0) {
                sphereIndices.push_back(k1);
                sphereIndices.push_back(k1 + 1);
                sphereIndices.push_back(k2);
            }
            if (i != (stackCount - 1)) {
                sphereIndices.push_back(k1 + 1);
                sphereIndices.push_back(k2 + 1);
                sphereIndices.push_back(k2);
            }
        }
    }
}

void generateCube() {
    cubeVertices = {
        {{-0.5f, -0.5f,  0.5f}, { 0.0f,  0.0f,  1.0f}, {0.0f, 0.0f}},
        {{ 0.5f, -0.5f,  0.5f}, { 0.0f,  0.0f,  1.0f}, {4.0f, 0.0f}},
        {{ 0.5f,  0.5f,  0.5f}, { 0.0f,  0.0f,  1.0f}, {4.0f, 4.0f}},
        {{-0.5f,  0.5f,  0.5f}, { 0.0f,  0.0f,  1.0f}, {0.0f, 4.0f}},

        {{ 0.5f, -0.5f, -0.5f}, { 0.0f,  0.0f, -1.0f}, {0.0f, 0.0f}},
        {{-0.5f, -0.5f, -0.5f}, { 0.0f,  0.0f, -1.0f}, {4.0f, 0.0f}},
        {{-0.5f,  0.5f, -0.5f}, { 0.0f,  0.0f, -1.0f}, {4.0f, 4.0f}},
        {{ 0.5f,  0.5f, -0.5f}, { 0.0f,  0.0f, -1.0f}, {0.0f, 4.0f}},

        {{-0.5f,  0.5f,  0.5f}, { 0.0f,  1.0f,  0.0f}, {0.0f, 0.0f}},
        {{ 0.5f,  0.5f,  0.5f}, { 0.0f,  1.0f,  0.0f}, {4.0f, 0.0f}},
        {{ 0.5f,  0.5f, -0.5f}, { 0.0f,  1.0f,  0.0f}, {4.0f, 4.0f}},
        {{-0.5f,  0.5f, -0.5f}, { 0.0f,  1.0f,  0.0f}, {0.0f, 4.0f}},

        {{-0.5f, -0.5f, -0.5f}, { 0.0f, -1.0f,  0.0f}, {0.0f, 0.0f}},
        {{ 0.5f, -0.5f, -0.5f}, { 0.0f, -1.0f,  0.0f}, {4.0f, 0.0f}},
        {{ 0.5f, -0.5f,  0.5f}, { 0.0f, -1.0f,  0.0f}, {4.0f, 4.0f}},
        {{-0.5f, -0.5f,  0.5f}, { 0.0f, -1.0f,  0.0f}, {0.0f, 4.0f}},

        {{ 0.5f, -0.5f,  0.5f}, { 1.0f,  0.0f,  0.0f}, {0.0f, 0.0f}},
        {{ 0.5f, -0.5f, -0.5f}, { 1.0f,  0.0f,  0.0f}, {4.0f, 0.0f}},
        {{ 0.5f,  0.5f, -0.5f}, { 1.0f,  0.0f,  0.0f}, {4.0f, 4.0f}},
        {{ 0.5f,  0.5f,  0.5f}, { 1.0f,  0.0f,  0.0f}, {0.0f, 4.0f}},

        {{-0.5f, -0.5f, -0.5f}, {-1.0f,  0.0f,  0.0f}, {0.0f, 0.0f}},
        {{-0.5f, -0.5f,  0.5f}, {-1.0f,  0.0f,  0.0f}, {4.0f, 0.0f}},
        {{-0.5f,  0.5f,  0.5f}, {-1.0f,  0.0f,  0.0f}, {4.0f, 4.0f}},
        {{-0.5f,  0.5f, -0.5f}, {-1.0f,  0.0f,  0.0f}, {0.0f, 4.0f}}
    };

    cubeIndices = {
        0,  1,  2,  2,  3,  0,
        4,  5,  6,  6,  7,  4,
        8,  9,  10, 10, 11, 8,
        12, 13, 14, 14, 15, 12,
        16, 17, 18, 18, 19, 16,
        20, 21, 22, 22, 23, 20
    };
}

void updateConeLines() {
    std::vector<glm::vec3> linePoints;
    const float coneLength = 2.0f;
    const int circleSegments = 16;

    for (const auto& spot : spotLights) {
        glm::vec3 apex = spot.position;
        glm::vec3 dir = glm::normalize(spot.direction);
        float radius = coneLength * tanf(glm::radians(spot.outerAngle));
        glm::vec3 baseCenter = apex + dir * coneLength;

        glm::vec3 arbitrary = (fabs(dir.y) < 0.99f) ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        glm::vec3 right = glm::normalize(glm::cross(dir, arbitrary));
        glm::vec3 up = glm::normalize(glm::cross(right, dir));

        linePoints.push_back(apex);
        linePoints.push_back(baseCenter);

        std::vector<glm::vec3> baseRing(circleSegments);
        for (int i = 0; i < circleSegments; ++i) {
            float angle = 2.0f * M_PI * i / circleSegments;
            baseRing[i] = baseCenter + (right * cosf(angle) + up * sinf(angle)) * radius;
        }

        for (int i = 0; i < circleSegments; ++i) {
            linePoints.push_back(baseRing[i]);
            linePoints.push_back(baseRing[(i + 1) % circleSegments]);
        }

        for (int i = 0; i < circleSegments; i += 4) {
            linePoints.push_back(apex);
            linePoints.push_back(baseRing[i]);
        }
    }

    coneLineVertexCount = static_cast<uint32_t>(linePoints.size());
    if (coneLineVertexCount > 0 && coneLineMappedData != nullptr) {
        memcpy(coneLineMappedData, linePoints.data(), sizeof(glm::vec3) * linePoints.size());
    }
}

std::vector<char> readSpvFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) file.open("../" + filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Shader not found: " + filename);
    size_t fileSize = (size_t)file.tellg();
    std::vector<char> buffer(fileSize);
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    file.close();
    return buffer;
}

VkShaderModule buildShaderModule(const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule shaderModule;
    vkCreateShaderModule(graphics::internal::context.device, &createInfo, nullptr, &shaderModule);
    return shaderModule;
}

void setupMaterialDescriptorSet(Material& mat) {
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = descriptorPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &materialSetLayout;
    vkAllocateDescriptorSets(graphics::internal::context.device, &allocInfo, &mat.descriptorSet);

    VkDescriptorImageInfo albedoInfo{globalTextureSampler, mat.albedo.imageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo specInfo{globalTextureSampler, mat.specular.imageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo emissiveInfo{globalTextureSampler, mat.emissive.imageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    std::array<VkWriteDescriptorSet, 3> writes{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mat.descriptorSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albedoInfo, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mat.descriptorSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &specInfo, nullptr, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mat.descriptorSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &emissiveInfo, nullptr, nullptr};
    vkUpdateDescriptorSets(graphics::internal::context.device, 3, writes.data(), 0, nullptr);
}

void initPipelinesAndDescriptors() {
    auto& context = graphics::internal::context;

    std::array<VkDescriptorSetLayoutBinding, 5> sceneBindings{};
    sceneBindings[0].binding = 0;
    sceneBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    sceneBindings[0].descriptorCount = 1;
    sceneBindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    sceneBindings[1].binding = 1;
    sceneBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sceneBindings[1].descriptorCount = 1;
    sceneBindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    sceneBindings[2].binding = 2;
    sceneBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sceneBindings[2].descriptorCount = 1;
    sceneBindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    sceneBindings[3].binding = 3;
    sceneBindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sceneBindings[3].descriptorCount = 1;
    sceneBindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    sceneBindings[4].binding = 4;
    sceneBindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sceneBindings[4].descriptorCount = 1;
    sceneBindings[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{};
    sceneLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sceneLayoutInfo.bindingCount = static_cast<uint32_t>(sceneBindings.size());
    sceneLayoutInfo.pBindings = sceneBindings.data();
    vkCreateDescriptorSetLayout(context.device, &sceneLayoutInfo, nullptr, &sceneSetLayout);

    VkDescriptorSetLayoutBinding dynamicObjBinding{};
    dynamicObjBinding.binding = 0;
    dynamicObjBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    dynamicObjBinding.descriptorCount = 1;
    dynamicObjBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dynamicObjLayoutInfo{};
    dynamicObjLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dynamicObjLayoutInfo.bindingCount = 1;
    dynamicObjLayoutInfo.pBindings = &dynamicObjBinding;
    vkCreateDescriptorSetLayout(context.device, &dynamicObjLayoutInfo, nullptr, &dynamicObjectSetLayout);

    std::array<VkDescriptorSetLayoutBinding, 3> materialBindings{};
    for (uint32_t b = 0; b < 3; ++b) {
        materialBindings[b].binding = b;
        materialBindings[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        materialBindings[b].descriptorCount = 1;
        materialBindings[b].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo matLayoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    matLayoutInfo.bindingCount = 3;
    matLayoutInfo.pBindings = materialBindings.data();
    vkCreateDescriptorSetLayout(context.device, &matLayoutInfo, nullptr, &materialSetLayout);

    VkPushConstantRange litPushRange{};
    litPushRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    litPushRange.offset = 0;
    litPushRange.size = sizeof(LitPushConstantData);

    std::array<VkDescriptorSetLayout, 3> litSetLayouts = {sceneSetLayout, dynamicObjectSetLayout, materialSetLayout};
    VkPipelineLayoutCreateInfo litPipelineLayoutInfo{};
    litPipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    litPipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(litSetLayouts.size());
    litPipelineLayoutInfo.pSetLayouts = litSetLayouts.data();
    litPipelineLayoutInfo.pushConstantRangeCount = 1;
    litPipelineLayoutInfo.pPushConstantRanges = &litPushRange;
    vkCreatePipelineLayout(context.device, &litPipelineLayoutInfo, nullptr, &litPipelineLayout);

    VkPushConstantRange shadowPushRange{};
    shadowPushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    shadowPushRange.offset = 0;
    shadowPushRange.size = sizeof(ShadowPushConstantData);

    VkPipelineLayoutCreateInfo shadowPipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    shadowPipelineLayoutInfo.setLayoutCount = 0;
    shadowPipelineLayoutInfo.pushConstantRangeCount = 1;
    shadowPipelineLayoutInfo.pPushConstantRanges = &shadowPushRange;
    vkCreatePipelineLayout(context.device, &shadowPipelineLayoutInfo, nullptr, &shadowPipelineLayout);

    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(PushConstantMarker);

    VkPipelineLayoutCreateInfo unlitPipelineLayoutInfo{};
    unlitPipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    unlitPipelineLayoutInfo.setLayoutCount = 0;
    unlitPipelineLayoutInfo.pushConstantRangeCount = 1;
    unlitPipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
    vkCreatePipelineLayout(context.device, &unlitPipelineLayoutInfo, nullptr, &unlitPipelineLayout);

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
    vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkVertexInputBindingDescription bindingDesc{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    std::array<VkVertexInputAttributeDescription, 3> attribDesc{};
    attribDesc[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)};
    attribDesc[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)};
    attribDesc[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)};
    vertexInputInfo.vertexBindingDescriptionCount = 1;
    vertexInputInfo.pVertexBindingDescriptions = &bindingDesc;
    vertexInputInfo.vertexAttributeDescriptionCount = 3;
    vertexInputInfo.pVertexAttributeDescriptions = attribDesc.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssemblyTriangles{};
    inputAssemblyTriangles.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssemblyTriangles.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    VkViewport viewport{0.0f, 0.0f, (float)context.swapchain_extent.width, (float)context.swapchain_extent.height, 0.0f, 1.0f};
    viewportState.pViewports = &viewport;
    viewportState.scissorCount = 1;
    VkRect2D scissor{{0, 0}, context.swapchain_extent};
    viewportState.pScissors = &scissor;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_BACK_BIT;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;
    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    auto vertLitCode = readSpvFile("shaders/shader.vert.spv");
    auto fragLitCode = readSpvFile("shaders/shader.frag.spv");
    VkShaderModule vertLitModule = buildShaderModule(vertLitCode);
    VkShaderModule fragLitModule = buildShaderModule(fragLitCode);
    VkPipelineShaderStageCreateInfo litStages[2]{};
    litStages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vertLitModule, "main", nullptr};
    litStages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fragLitModule, "main", nullptr};

    VkGraphicsPipelineCreateInfo litPipelineInfo{};
    litPipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    litPipelineInfo.stageCount = 2;
    litPipelineInfo.pStages = litStages;
    litPipelineInfo.pVertexInputState = &vertexInputInfo;
    litPipelineInfo.pInputAssemblyState = &inputAssemblyTriangles;
    litPipelineInfo.pViewportState = &viewportState;
    litPipelineInfo.pRasterizationState = &rasterizer;
    litPipelineInfo.pMultisampleState = &multisampling;
    litPipelineInfo.pDepthStencilState = &depthStencil;
    litPipelineInfo.pColorBlendState = &colorBlending;
    litPipelineInfo.layout = litPipelineLayout;
    litPipelineInfo.renderPass = context.render_pass;
    vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &litPipelineInfo, nullptr, &litPipeline);
    vkDestroyShaderModule(context.device, fragLitModule, nullptr);
    vkDestroyShaderModule(context.device, vertLitModule, nullptr);

    auto vertShadowCode = readSpvFile("shaders/shadow.vert.spv");
    VkShaderModule vertShadowModule = buildShaderModule(vertShadowCode);
    VkPipelineShaderStageCreateInfo shadowStage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vertShadowModule, "main", nullptr};

    VkPipelineViewportStateCreateInfo shadowViewportState{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    shadowViewportState.viewportCount = 1;
    shadowViewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo shadowRasterizer = rasterizer;
    shadowRasterizer.depthBiasEnable = VK_TRUE;

    VkPipelineColorBlendStateCreateInfo shadowColorBlending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    shadowColorBlending.attachmentCount = 0;

    std::array<VkDynamicState, 3> shadowDynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS
    };
    VkPipelineDynamicStateCreateInfo shadowDynamicStateInfo{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    shadowDynamicStateInfo.dynamicStateCount = static_cast<uint32_t>(shadowDynamicStates.size());
    shadowDynamicStateInfo.pDynamicStates = shadowDynamicStates.data();

    VkFormat shadowDepthFormat = VK_FORMAT_D32_SFLOAT;
    VkPipelineRenderingCreateInfo shadowRenderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    shadowRenderingInfo.depthAttachmentFormat = shadowDepthFormat;

    VkGraphicsPipelineCreateInfo shadowPipelineInfo{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    shadowPipelineInfo.pNext = &shadowRenderingInfo;
    shadowPipelineInfo.stageCount = 1;
    shadowPipelineInfo.pStages = &shadowStage;
    shadowPipelineInfo.pVertexInputState = &vertexInputInfo;
    shadowPipelineInfo.pInputAssemblyState = &inputAssemblyTriangles;
    shadowPipelineInfo.pViewportState = &shadowViewportState;
    shadowPipelineInfo.pRasterizationState = &shadowRasterizer;
    shadowPipelineInfo.pMultisampleState = &multisampling;
    shadowPipelineInfo.pDepthStencilState = &depthStencil;
    shadowPipelineInfo.pColorBlendState = &shadowColorBlending;
    shadowPipelineInfo.pDynamicState = &shadowDynamicStateInfo;
    shadowPipelineInfo.layout = shadowPipelineLayout;
    shadowPipelineInfo.renderPass = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &shadowPipelineInfo, nullptr, &shadowPipeline);
    vkDestroyShaderModule(context.device, vertShadowModule, nullptr);

    auto vertUnlitCode = readSpvFile("shaders/unlit.vert.spv");
    auto fragUnlitCode = readSpvFile("shaders/unlit.frag.spv");
    VkShaderModule vertUnlitModule = buildShaderModule(vertUnlitCode);
    VkShaderModule fragUnlitModule = buildShaderModule(fragUnlitCode);
    VkPipelineShaderStageCreateInfo unlitStages[2]{};
    unlitStages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vertUnlitModule, "main", nullptr};
    unlitStages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fragUnlitModule, "main", nullptr};

    VkGraphicsPipelineCreateInfo unlitMeshInfo = litPipelineInfo;
    unlitMeshInfo.pStages = unlitStages;
    unlitMeshInfo.layout = unlitPipelineLayout;
    vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &unlitMeshInfo, nullptr, &unlitMeshPipeline);

    VkPipelineVertexInputStateCreateInfo lineVertexInputInfo{};
    lineVertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkVertexInputBindingDescription lineBindingDesc{0, sizeof(glm::vec3), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription lineAttribDesc{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    lineVertexInputInfo.vertexBindingDescriptionCount = 1;
    lineVertexInputInfo.pVertexBindingDescriptions = &lineBindingDesc;
    lineVertexInputInfo.vertexAttributeDescriptionCount = 1;
    lineVertexInputInfo.pVertexAttributeDescriptions = &lineAttribDesc;

    VkPipelineInputAssemblyStateCreateInfo inputAssemblyLines{};
    inputAssemblyLines.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssemblyLines.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;

    VkPipelineRasterizationStateCreateInfo lineRasterizer = rasterizer;
    lineRasterizer.cullMode = VK_CULL_MODE_NONE;

    VkGraphicsPipelineCreateInfo unlitLineInfo = unlitMeshInfo;
    unlitLineInfo.pVertexInputState = &lineVertexInputInfo;
    unlitLineInfo.pInputAssemblyState = &inputAssemblyLines;
    unlitLineInfo.pRasterizationState = &lineRasterizer;
    vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &unlitLineInfo, nullptr, &unlitLinePipeline);

    vkDestroyShaderModule(context.device, fragUnlitModule, nullptr);
    vkDestroyShaderModule(context.device, vertUnlitModule, nullptr);

    std::array<VkDescriptorPoolSize, 3> poolSizes{};
    poolSizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4};
    poolSizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    poolSizes[2] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 36};

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = 16;
    vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool);

    VkDescriptorSetAllocateInfo sceneAllocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptorPool, 1, &sceneSetLayout};
    vkAllocateDescriptorSets(context.device, &sceneAllocInfo, &sceneDescriptorSet);

    VkDescriptorSetAllocateInfo dynObjAllocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptorPool, 1, &dynamicObjectSetLayout};
    vkAllocateDescriptorSets(context.device, &dynObjAllocInfo, &dynamicObjectDescriptorSet);

    VkDescriptorBufferInfo sceneBufInfo{sceneBuffer, 0, sizeof(SceneUBO)};
    VkDescriptorBufferInfo pointBufInfo{pointLightSSBO, 0, sizeof(GPUPrivatePointLight) * MAX_LIGHTS_CAPACITY};
    VkDescriptorBufferInfo spotBufInfo{spotLightSSBO, 0, sizeof(GPUPrivateSpotLight) * MAX_LIGHTS_CAPACITY};
    VkDescriptorImageInfo dirShadowImgInfo{shadowSampler, dirShadowMap.imageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo spotShadowImgInfo{shadowSampler, spotShadowMap.imageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    std::array<VkWriteDescriptorSet, 5> sceneWrites{};
    sceneWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sceneDescriptorSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &sceneBufInfo, nullptr};
    sceneWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sceneDescriptorSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pointBufInfo, nullptr};
    sceneWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sceneDescriptorSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &spotBufInfo, nullptr};
    sceneWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sceneDescriptorSet, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dirShadowImgInfo, nullptr, nullptr};
    sceneWrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sceneDescriptorSet, 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &spotShadowImgInfo, nullptr, nullptr};
    vkUpdateDescriptorSets(context.device, 5, sceneWrites.data(), 0, nullptr);

    VkDescriptorBufferInfo dynObjBufInfo{dynamicObjectBuffer, 0, sizeof(ObjectUBO)};
    VkWriteDescriptorSet dynWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dynamicObjectDescriptorSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &dynObjBufInfo, nullptr};
    vkUpdateDescriptorSets(context.device, 1, &dynWrite, 0, nullptr);
}

void renderShadowMap(VkCommandBuffer cmd, VulkanTexture& shadowMap, const glm::mat4& lightSpaceMatrix) {
    VkImageMemoryBarrier toAttachmentBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toAttachmentBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toAttachmentBarrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toAttachmentBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toAttachmentBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toAttachmentBarrier.image = shadowMap.image;
    toAttachmentBarrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    toAttachmentBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toAttachmentBarrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0, 0, nullptr, 0, nullptr, 1, &toAttachmentBarrier);

    VkRenderingAttachmentInfo depthAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depthAttachment.imageView = shadowMap.imageView;
    depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAttachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo renderingInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
    renderingInfo.renderArea = {{0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE}};
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = 0;
    renderingInfo.pDepthAttachment = &depthAttachment;

    vkCmdBeginRendering(cmd, &renderingInfo);

    VkViewport shadowViewport{0.0f, 0.0f, (float)SHADOW_MAP_SIZE, (float)SHADOW_MAP_SIZE, 0.0f, 1.0f};
    VkRect2D shadowScissor{{0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE}};
    vkCmdSetViewport(cmd, 0, 1, &shadowViewport);
    vkCmdSetScissor(cmd, 0, 1, &shadowScissor);
    vkCmdSetDepthBias(cmd, depthBiasConstant, 0.0f, depthBiasSlope);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);

    VkDeviceSize offset = 0;
    for (size_t o = 0; o < sceneObjects.size(); ++o) {
        if (o == 0) continue;
        glm::mat4 model = glm::mat4(1.0f);
        model = glm::translate(model, sceneObjects[o].position);
        model = glm::rotate(model, glm::radians(sceneObjects[o].rotation.x), glm::vec3(1, 0, 0));
        model = glm::rotate(model, glm::radians(sceneObjects[o].rotation.y), glm::vec3(0, 1, 0));
        model = glm::rotate(model, glm::radians(sceneObjects[o].rotation.z), glm::vec3(0, 0, 1));
        model = glm::scale(model, sceneObjects[o].scale);

        ShadowPushConstantData shadowPC{lightSpaceMatrix * model};
        vkCmdPushConstants(cmd, shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ShadowPushConstantData), &shadowPC);

        if (sceneObjects[o].meshType == 0) {
            vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, &offset);
            vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, static_cast<uint32_t>(sphereIndices.size()), 1, 0, 0, 0);
        } else {
            vkCmdBindVertexBuffers(cmd, 0, 1, &cubeVertexBuffer, &offset);
            vkCmdBindIndexBuffer(cmd, cubeIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, static_cast<uint32_t>(cubeIndices.size()), 1, 0, 0, 0);
        }
    }

    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier toShaderReadBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toShaderReadBarrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toShaderReadBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShaderReadBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderReadBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderReadBarrier.image = shadowMap.image;
    toShaderReadBarrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    toShaderReadBarrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toShaderReadBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &toShaderReadBarrier);
}

bool initialize() {
    auto& context = graphics::internal::context;

    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(context.physical_device, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(context.physical_device, &queueFamilyCount, queueFamilies.data());
    uint32_t graphicsQueueFamilyIndex = 0;
    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        if (queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            graphicsQueueFamilyIndex = i;
            break;
        }
    }
    VkCommandPoolCreateInfo cmdPoolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmdPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cmdPoolInfo.queueFamilyIndex = graphicsQueueFamilyIndex;
    vkCreateCommandPool(context.device, &cmdPoolInfo, nullptr, &oneTimeCommandPool);

    generateSphere(1.0f, 32, 32);
    generateCube();

    createDeviceLocalBuffer(sizeof(Vertex) * sphereVertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, sphereVertices.data(), vertexBuffer, vertexBufferAllocation);
    createDeviceLocalBuffer(sizeof(uint32_t) * sphereIndices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, sphereIndices.data(), indexBuffer, indexBufferAllocation);

    createDeviceLocalBuffer(sizeof(Vertex) * cubeVertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, cubeVertices.data(), cubeVertexBuffer, cubeVertexBufferAllocation);
    createDeviceLocalBuffer(sizeof(uint32_t) * cubeIndices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, cubeIndices.data(), cubeIndexBuffer, cubeIndexBufferAllocation);

    coneLineMappedData = createBuffer(sizeof(glm::vec3) * 1024, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, coneLineBuffer, coneLineBufferAllocation);

    sceneMappedData = createBuffer(sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, sceneBuffer, sceneBufferAllocation);

    VkPhysicalDeviceProperties gpuProps;
    vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &gpuProps);
    size_t minAlignment = gpuProps.limits.minUniformBufferOffsetAlignment;
    dynamicUboAlignment = sizeof(ObjectUBO);
    if (minAlignment > 0) {
        dynamicUboAlignment = (dynamicUboAlignment + minAlignment - 1) & ~(minAlignment - 1);
    }
    dynamicObjectMappedData = createBuffer(dynamicUboAlignment * 16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, dynamicObjectBuffer, dynamicObjectBufferAllocation);

    pointLightSSBOMappedData = createBuffer(sizeof(GPUPrivatePointLight) * MAX_LIGHTS_CAPACITY, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, pointLightSSBO, pointLightSSBOAllocation);
    spotLightSSBOMappedData = createBuffer(sizeof(GPUPrivateSpotLight) * MAX_LIGHTS_CAPACITY, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spotLightSSBO, spotLightSSBOAllocation);

    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    vkCreateSampler(graphics::internal::context.device, &samplerInfo, nullptr, &globalTextureSampler);

    VkSamplerCreateInfo shadowSamplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    shadowSamplerInfo.magFilter = VK_FILTER_LINEAR;
    shadowSamplerInfo.minFilter = VK_FILTER_LINEAR;
    shadowSamplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    shadowSamplerInfo.compareEnable = VK_TRUE;
    shadowSamplerInfo.compareOp = VK_COMPARE_OP_LESS;
    shadowSamplerInfo.unnormalizedCoordinates = VK_FALSE;
    vkCreateSampler(graphics::internal::context.device, &shadowSamplerInfo, nullptr, &shadowSampler);

    dirShadowMap = createShadowMapTexture(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
    spotShadowMap = createShadowMapTexture(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);

    uint32_t blackPixel = 0xFF000000;
    defaultBlackTexture = createTextureFromPixels(&blackPixel, 1, 1, VK_FORMAT_R8G8B8A8_UNORM);

    initPipelinesAndDescriptors();

    Material mat1;
    mat1.name = "Checkerboard & Emissive Core";
    mat1.albedo = generateProceduralCheckerboard(256, 256, 0xFFFFFFFF, 0xFF2233AA);
    mat1.specular = generateProceduralCheckerboard(256, 256, 0xFFFFFFFF, 0xFF000000);
    mat1.emissive = generateProceduralCheckerboard(256, 256, 0xFF00AAFF, 0xFF000000);
    setupMaterialDescriptorSet(mat1);
    loadedMaterials.push_back(mat1);

    Material mat2;
    mat2.name = "File Texture / Lava Grid";
    mat2.albedo = loadTextureFromFile("textures/albedo.png");
    mat2.specular = defaultBlackTexture;
    mat2.emissive = generateProceduralCheckerboard(128, 128, 0xFF0055FF, 0xFF000000);
    setupMaterialDescriptorSet(mat2);
    loadedMaterials.push_back(mat2);

    Material matFloor;
    matFloor.name = "Floor / Wall Checkerboard";
    matFloor.albedo = generateProceduralCheckerboard(256, 256, 0xFFDDDDDD, 0xFF666666);
    matFloor.specular = defaultBlackTexture;
    matFloor.emissive = defaultBlackTexture;
    setupMaterialDescriptorSet(matFloor);
    loadedMaterials.push_back(matFloor);

    sceneObjects.push_back({{ 0.0f, -1.6f,  0.0f}, {0.0f, 0.0f, 0.0f}, {14.0f, 0.2f, 14.0f}, 2, false, 1});
    sceneObjects.push_back({{ 0.0f,  1.4f, -4.5f}, {0.0f, 0.0f, 0.0f}, {14.0f, 6.0f,  0.2f}, 2, false, 1});
    sceneObjects.push_back({{-1.6f,  0.0f,  0.0f}, {0.0f, 0.0f, 0.0f}, { 1.2f, 1.2f,  1.2f}, 0, false, 0});
    sceneObjects.push_back({{ 1.6f,  0.0f,  0.0f}, {0.0f, 0.0f, 0.0f}, { 1.2f, 1.2f,  1.2f}, 1, true,  0});

    pointLights.push_back({{-2.5f, 2.5f, 1.5f}, {1.0f, 0.2f, 0.2f}, 2.0f});
    spotLights.push_back({{2.8f, 3.5f, 3.0f}, {-0.5f, -0.7f, -0.6f}, {1.0f, 0.95f, 0.8f}, 12.0f, 18.0f, 30.0f});

    return true;
}

void shutdown() {
    auto& context = graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);

    vkDestroySampler(context.device, globalTextureSampler, nullptr);
    vkDestroySampler(context.device, shadowSampler, nullptr);

    vkDestroyImageView(context.device, dirShadowMap.imageView, nullptr);
    vmaDestroyImage(context.allocator, dirShadowMap.image, dirShadowMap.allocation);
    vkDestroyImageView(context.device, spotShadowMap.imageView, nullptr);
    vmaDestroyImage(context.allocator, spotShadowMap.image, spotShadowMap.allocation);

    for (auto& mat : loadedMaterials) {
        if (mat.albedo.imageView) vkDestroyImageView(context.device, mat.albedo.imageView, nullptr);
        if (mat.albedo.image) vmaDestroyImage(context.allocator, mat.albedo.image, mat.albedo.allocation);
        if (mat.specular.imageView && mat.specular.imageView != defaultBlackTexture.imageView) vkDestroyImageView(context.device, mat.specular.imageView, nullptr);
        if (mat.specular.image && mat.specular.image != defaultBlackTexture.image) vmaDestroyImage(context.allocator, mat.specular.image, mat.specular.allocation);
        if (mat.emissive.imageView && mat.emissive.imageView != defaultBlackTexture.imageView) vkDestroyImageView(context.device, mat.emissive.imageView, nullptr);
        if (mat.emissive.image && mat.emissive.image != defaultBlackTexture.image) vmaDestroyImage(context.allocator, mat.emissive.image, mat.emissive.allocation);
    }
    vkDestroyImageView(context.device, defaultBlackTexture.imageView, nullptr);
    vmaDestroyImage(context.allocator, defaultBlackTexture.image, defaultBlackTexture.allocation);

    vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, sceneSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, dynamicObjectSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, materialSetLayout, nullptr);

    vkDestroyPipeline(context.device, litPipeline, nullptr);
    vkDestroyPipeline(context.device, shadowPipeline, nullptr);
    vkDestroyPipeline(context.device, unlitMeshPipeline, nullptr);
    vkDestroyPipeline(context.device, unlitLinePipeline, nullptr);
    vkDestroyPipelineLayout(context.device, litPipelineLayout, nullptr);
    vkDestroyPipelineLayout(context.device, shadowPipelineLayout, nullptr);
    vkDestroyPipelineLayout(context.device, unlitPipelineLayout, nullptr);

    vmaDestroyBuffer(context.allocator, coneLineBuffer, coneLineBufferAllocation);
    vmaDestroyBuffer(context.allocator, pointLightSSBO, pointLightSSBOAllocation);
    vmaDestroyBuffer(context.allocator, spotLightSSBO, spotLightSSBOAllocation);
    vmaDestroyBuffer(context.allocator, sceneBuffer, sceneBufferAllocation);
    vmaDestroyBuffer(context.allocator, dynamicObjectBuffer, dynamicObjectBufferAllocation);
    vmaDestroyBuffer(context.allocator, vertexBuffer, vertexBufferAllocation);
    vmaDestroyBuffer(context.allocator, indexBuffer, indexBufferAllocation);
    vmaDestroyBuffer(context.allocator, cubeVertexBuffer, cubeVertexBufferAllocation);
    vmaDestroyBuffer(context.allocator, cubeIndexBuffer, cubeIndexBufferAllocation);

    vkDestroyCommandPool(context.device, oneTimeCommandPool, nullptr);
}

void update(double time) {
    accumulatedAppTime = time;

    ImGui::Begin("Lab 4 Control Panel");

    if (ImGui::CollapsingHeader("Camera Controls", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Camera Pos", &cameraPos.x, -15.0f, 15.0f);
        ImGui::SliderFloat("Yaw", &cameraYaw, -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch", &cameraPitch, -89.0f, 89.0f);
        ImGui::SliderFloat("FOV", &cameraFov, 15.0f, 90.0f);
    }

    if (ImGui::CollapsingHeader("Shadow Mapping (Lab 4)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Enable Directional Shadow", &enableDirShadow);
        ImGui::Checkbox("Enable Spotlight #1 Shadow (Grade 5)", &enableSpotShadow);
        ImGui::SliderFloat("Ortho Area Size", &shadowOrthoSize, 2.0f, 25.0f);
        ImGui::SliderFloat("Depth Bias Constant", &depthBiasConstant, 0.0f, 10.0f);
        ImGui::SliderFloat("Depth Bias Slope", &depthBiasSlope, 0.0f, 10.0f);
    }

    if (ImGui::CollapsingHeader("Light Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Show Light Markers (Spheres)", &showLightMarkers);
        ImGui::Checkbox("Show Spotlight Cones (Lines)", &showSpotCones);
    }

    if (ImGui::CollapsingHeader("Directional & Ambient Light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Enable Directional Light", &enableDirLight);
        ImGui::Checkbox("Enable Ambient Light", &enableAmbient);
        ImGui::Separator();

        if (enableDirLight) {
            ImGui::SliderFloat3("Sun Direction", &dirLightDir.x, -1.0f, 1.0f);
            ImGui::ColorEdit3("Sun Color", &dirLightColor.x);
            ImGui::SliderFloat("Sun Intensity", &dirLightIntensity, 0.0f, 5.0f);
        }

        if (enableAmbient) {
            ImGui::ColorEdit3("Ambient Color", &ambientColor.x);
        }
    }

    if (ImGui::CollapsingHeader("Objects & Materials (Dynamic UBO)")) {
        for (size_t o = 0; o < sceneObjects.size(); ++o) {
            ImGui::PushID((int)o);
            char title[32]; sprintf(title, "Object #%d", (int)o + 1);
            if (ImGui::TreeNode(title)) {
                ImGui::SliderFloat3("Position", &sceneObjects[o].position.x, -8.0f, 8.0f);
                ImGui::SliderFloat3("Rotation", &sceneObjects[o].rotation.x, -180.0f, 180.0f);
                ImGui::SliderFloat3("Scale", &sceneObjects[o].scale.x, 0.1f, 15.0f);

                if (ImGui::BeginCombo("Material (Texture)", loadedMaterials[sceneObjects[o].materialIndex].name.c_str())) {
                    for (int m = 0; m < (int)loadedMaterials.size(); ++m) {
                        bool isSelected = (sceneObjects[o].materialIndex == m);
                        if (ImGui::Selectable(loadedMaterials[m].name.c_str(), isSelected)) {
                            sceneObjects[o].materialIndex = m;
                        }
                        if (isSelected) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }

                ImGui::Checkbox("Enable Non-Trivial Sampling", &sceneObjects[o].nonTrivial);
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Point Lights (SSBO Array)")) {
        if (ImGui::Button("+ Add Point Light") && pointLights.size() < MAX_LIGHTS_CAPACITY) {
            pointLights.push_back({{0.0f, 2.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 2.0f});
        }
        for (int i = 0; i < (int)pointLights.size(); ++i) {
            ImGui::PushID(i);
            char label[32]; sprintf(label, "Point Light #%d", i + 1);
            if (ImGui::TreeNode(label)) {
                ImGui::SliderFloat3("Position", &pointLights[i].position.x, -8.0f, 8.0f);
                ImGui::ColorEdit3("Color", &pointLights[i].color.x);
                ImGui::SliderFloat("Intensity", &pointLights[i].intensity, 0.0f, 10.0f);
                if (ImGui::Button("Delete Light")) {
                    pointLights.erase(pointLights.begin() + i);
                    ImGui::TreePop(); ImGui::PopID(); break;
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Spotlights (SSBO Array)", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("+ Add Spotlight") && spotLights.size() < MAX_LIGHTS_CAPACITY) {
            spotLights.push_back({{0.0f, 3.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 8.0f, 15.0f, 25.0f});
        }
        for (int j = 0; j < (int)spotLights.size(); ++j) {
            ImGui::PushID(1000 + j);
            char label[32]; sprintf(label, "Spotlight #%d", j + 1);
            if (ImGui::TreeNode(label)) {
                ImGui::SliderFloat3("Position", &spotLights[j].position.x, -8.0f, 8.0f);
                ImGui::SliderFloat3("Direction", &spotLights[j].direction.x, -1.0f, 1.0f);
                ImGui::ColorEdit3("Color", &spotLights[j].color.x);
                ImGui::SliderFloat("Intensity", &spotLights[j].intensity, 0.0f, 20.0f);
                ImGui::SliderFloat("Inner Angle", &spotLights[j].innerAngle, 1.0f, 45.0f);
                ImGui::SliderFloat("Outer Angle", &spotLights[j].outerAngle, spotLights[j].innerAngle, 60.0f);
                if (ImGui::Button("Delete Spotlight")) {
                    spotLights.erase(spotLights.begin() + j);
                    ImGui::TreePop(); ImGui::PopID(); break;
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    ImGui::End();
    updateConeLines();
}

void render(const graphics::internal::FrameData& fd) {
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(fd.command_buffer, &beginInfo);

    glm::mat4 clipMatrix = glm::mat4(1.0f);
    clipMatrix[1][1] = -1.0f;
    clipMatrix[2][2] = 0.5f;
    clipMatrix[3][2] = 0.5f;

    glm::vec3 normDirLight = glm::normalize(dirLightDir);
    if (glm::length(dirLightDir) < 0.0001f) normDirLight = glm::vec3(0.0f, -1.0f, 0.0f);
    glm::vec3 dirLightPos = -normDirLight * 15.0f;
    glm::vec3 dirUp = (fabs(normDirLight.y) > 0.99f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
    glm::mat4 dirLightView = glm::lookAt(dirLightPos, glm::vec3(0.0f), dirUp);
    glm::mat4 dirLightProj = clipMatrix * glm::ortho(-shadowOrthoSize, shadowOrthoSize, -shadowOrthoSize, shadowOrthoSize, 0.1f, 40.0f);
    glm::mat4 dirLightSpaceMatrix = dirLightProj * dirLightView;

    glm::mat4 spotLightSpaceMatrix = glm::mat4(1.0f);
    if (!spotLights.empty()) {
        glm::vec3 sDir = glm::normalize(spotLights[0].direction);
        if (glm::length(spotLights[0].direction) < 0.0001f) sDir = glm::vec3(0.0f, -1.0f, 0.0f);
        glm::vec3 sUp = (fabs(sDir.y) > 0.99f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
        glm::mat4 spotView = glm::lookAt(spotLights[0].position, spotLights[0].position + sDir, sUp);
        float spotFov = glm::clamp(spotLights[0].outerAngle * 2.0f, 10.0f, 170.0f);
        glm::mat4 spotProj = clipMatrix * glm::perspective(glm::radians(spotFov), 1.0f, 0.1f, 40.0f);
        spotLightSpaceMatrix = spotProj * spotView;
    }

    renderShadowMap(fd.command_buffer, dirShadowMap, dirLightSpaceMatrix);
    if (!spotLights.empty() && enableSpotShadow) {
        renderShadowMap(fd.command_buffer, spotShadowMap, spotLightSpaceMatrix);
    }

    std::array<VkClearValue, 2> clearValues{};
    clearValues[0].color = {{0.03f, 0.03f, 0.05f, 1.0f}};
    clearValues[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo renderPassInfo{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    renderPassInfo.renderPass = graphics::internal::context.render_pass;
    renderPassInfo.framebuffer = fd.framebuffer;
    renderPassInfo.renderArea.offset = {0, 0};
    renderPassInfo.renderArea.extent = graphics::internal::context.swapchain_extent;
    renderPassInfo.clearValueCount = static_cast<uint32_t>(clearValues.size());
    renderPassInfo.pClearValues = clearValues.data();

    vkCmdBeginRenderPass(fd.command_buffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

    float aspect = (float)graphics::internal::context.swapchain_extent.width / (float)graphics::internal::context.swapchain_extent.height;
    glm::mat4 proj = clipMatrix * glm::perspective(glm::radians(cameraFov), aspect, 0.1f, 100.0f);

    glm::vec3 front;
    front.x = cosf(glm::radians(cameraYaw)) * cosf(glm::radians(cameraPitch));
    front.y = sinf(glm::radians(cameraPitch));
    front.z = sinf(glm::radians(cameraYaw)) * cosf(glm::radians(cameraPitch));
    front = glm::normalize(front);
    glm::mat4 view = glm::lookAt(cameraPos, cameraPos + front, glm::vec3(0.0f, 1.0f, 0.0f));

    SceneUBO sceneUBO{};
    sceneUBO.view = view;
    sceneUBO.proj = proj;
    sceneUBO.dirLightSpaceMatrix = dirLightSpaceMatrix;
    sceneUBO.spotLightSpaceMatrix = spotLightSpaceMatrix;
    sceneUBO.viewPos = glm::vec4(cameraPos, 1.0f);
    sceneUBO.ambientColor = enableAmbient ? glm::vec4(ambientColor, 1.0f) : glm::vec4(0.0f);
    sceneUBO.dirLightDir = glm::vec4(normDirLight, 0.0f);
    sceneUBO.dirLightColor = enableDirLight ? glm::vec4(dirLightColor * dirLightIntensity, 1.0f) : glm::vec4(0.0f);
    sceneUBO.pointLightCount = static_cast<int>(pointLights.size());
    sceneUBO.spotLightCount = static_cast<int>(spotLights.size());
    sceneUBO.enableDirShadow = enableDirShadow ? 1 : 0;
    sceneUBO.enableSpotShadow = (!spotLights.empty() && enableSpotShadow) ? 1 : 0;
    memcpy(sceneMappedData, &sceneUBO, sizeof(SceneUBO));

    if (!pointLights.empty() && pointLightSSBOMappedData != nullptr) {
        std::vector<GPUPrivatePointLight> gpuPoints(pointLights.size());
        for (size_t i = 0; i < pointLights.size(); ++i) {
            gpuPoints[i].position = glm::vec4(pointLights[i].position, 1.0f);
            gpuPoints[i].color = glm::vec4(pointLights[i].color * pointLights[i].intensity, 1.0f);
        }
        memcpy(pointLightSSBOMappedData, gpuPoints.data(), sizeof(GPUPrivatePointLight) * gpuPoints.size());
    }

    if (!spotLights.empty() && spotLightSSBOMappedData != nullptr) {
        std::vector<GPUPrivateSpotLight> gpuSpots(spotLights.size());
        for (size_t j = 0; j < spotLights.size(); ++j) {
            float inCos = cosf(glm::radians(spotLights[j].innerAngle));
            float outCos = cosf(glm::radians(spotLights[j].outerAngle));
            gpuSpots[j].position = glm::vec4(spotLights[j].position, inCos);
            gpuSpots[j].direction = glm::vec4(glm::normalize(spotLights[j].direction), outCos);
            gpuSpots[j].color = glm::vec4(spotLights[j].color * spotLights[j].intensity, 1.0f);
        }
        memcpy(spotLightSSBOMappedData, gpuSpots.data(), sizeof(GPUPrivateSpotLight) * gpuSpots.size());
    }

    for (size_t o = 0; o < sceneObjects.size(); ++o) {
        glm::mat4 model = glm::mat4(1.0f);
        model = glm::translate(model, sceneObjects[o].position);
        model = glm::rotate(model, glm::radians(sceneObjects[o].rotation.x), glm::vec3(1, 0, 0));
        model = glm::rotate(model, glm::radians(sceneObjects[o].rotation.y), glm::vec3(0, 1, 0));
        model = glm::rotate(model, glm::radians(sceneObjects[o].rotation.z), glm::vec3(0, 0, 1));
        model = glm::scale(model, sceneObjects[o].scale);

        ObjectUBO objUBO{};
        objUBO.model = model;
        objUBO.albedo = glm::vec4(matAlbedo, 1.0f);
        objUBO.specular = glm::vec4(matSpecular, matShininess);

        char* dstPtr = (char*)dynamicObjectMappedData + (o * dynamicUboAlignment);
        memcpy(dstPtr, &objUBO, sizeof(ObjectUBO));
    }

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipeline);
    VkDeviceSize offset = 0;

    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipelineLayout, 0, 1, &sceneDescriptorSet, 0, nullptr);

    for (size_t o = 0; o < sceneObjects.size(); ++o) {
        uint32_t dynamicOffset = static_cast<uint32_t>(o * dynamicUboAlignment);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipelineLayout, 1, 1, &dynamicObjectDescriptorSet, 1, &dynamicOffset);

        int matIdx = sceneObjects[o].materialIndex;
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipelineLayout, 2, 1, &loadedMaterials[matIdx].descriptorSet, 0, nullptr);

        LitPushConstantData litPC;
        litPC.time = static_cast<float>(accumulatedAppTime);
        litPC.nonTrivialSampling = sceneObjects[o].nonTrivial ? 1 : 0;
        vkCmdPushConstants(fd.command_buffer, litPipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(LitPushConstantData), &litPC);

        if (sceneObjects[o].meshType == 0) {
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer, &offset);
            vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(sphereIndices.size()), 1, 0, 0, 0);
        } else {
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &cubeVertexBuffer, &offset);
            vkCmdBindIndexBuffer(fd.command_buffer, cubeIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(cubeIndices.size()), 1, 0, 0, 0);
        }
    }

    if (showLightMarkers) {
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, unlitMeshPipeline);
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer, &offset);
        vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer, 0, VK_INDEX_TYPE_UINT32);

        for (const auto& light : pointLights) {
            glm::mat4 markerModel = glm::translate(glm::mat4(1.0f), light.position);
            markerModel = glm::scale(markerModel, glm::vec3(0.08f));
            PushConstantMarker pc{proj * view * markerModel, glm::vec4(light.color, 1.0f)};
            vkCmdPushConstants(fd.command_buffer, unlitPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstantMarker), &pc);
            vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(sphereIndices.size()), 1, 0, 0, 0);
        }

        for (const auto& spot : spotLights) {
            glm::mat4 markerModel = glm::translate(glm::mat4(1.0f), spot.position);
            markerModel = glm::scale(markerModel, glm::vec3(0.1f));
            PushConstantMarker pc{proj * view * markerModel, glm::vec4(spot.color, 1.0f)};
            vkCmdPushConstants(fd.command_buffer, unlitPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstantMarker), &pc);
            vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(sphereIndices.size()), 1, 0, 0, 0);
        }
    }

    if (showSpotCones && coneLineVertexCount > 0) {
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, unlitLinePipeline);
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &coneLineBuffer, &offset);
        PushConstantMarker pcLines{proj * view, glm::vec4(1.0f, 1.0f, 1.0f, 1.0f)};
        vkCmdPushConstants(fd.command_buffer, unlitPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstantMarker), &pcLines);
        vkCmdDraw(fd.command_buffer, coneLineVertexCount, 1, 0, 0);
    }

    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

}
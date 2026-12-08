#pragma once
#include <glm/glm.hpp>

namespace graphics::internal {
    struct FrameData;
}

namespace application {

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
};

bool initialize();
void update(double time);
void render(const graphics::internal::FrameData& fd);
void shutdown();

}
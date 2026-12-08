#version 450

struct PointLight {
    vec4 position;
    vec4 color;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
};

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 view;
    mat4 proj;
    mat4 dirLightSpaceMatrix;
    mat4 spotLightSpaceMatrix;
    vec4 viewPos;
    vec4 ambientColor;
    vec4 dirLightDir;
    vec4 dirLightColor;
    int pointLightCount;
    int spotLightCount;
    int enableDirShadow;
    int enableSpotShadow;
} scene;

layout(std430, set = 0, binding = 1) readonly buffer PointLightBuffer {
    PointLight pointLights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLightBuffer {
    SpotLight spotLights[];
};

layout(set = 0, binding = 3) uniform sampler2DShadow dirShadowMap;
layout(set = 0, binding = 4) uniform sampler2DShadow spotShadowMap;

layout(set = 1, binding = 0) uniform ObjectUBO {
    mat4 model;
    vec4 albedo;
    vec4 specular;
} object;

layout(set = 2, binding = 0) uniform sampler2D albedoMap;
layout(set = 2, binding = 1) uniform sampler2D specularMap;
layout(set = 2, binding = 2) uniform sampler2D emissiveMap;

layout(push_constant) uniform LitPushConstants {
    float time;
    int nonTrivialSampling;
} pc;

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;
layout(location = 3) in vec4 fragPosDirLightSpace;
layout(location = 4) in vec4 fragPosSpotLightSpace;

layout(location = 0) out vec4 outColor;

float calculateShadow(sampler2DShadow shadowMap, vec4 fragPosLightSpace) {
    vec3 projCoords = fragPosLightSpace.xyz / fragPosLightSpace.w;
    projCoords.xy = projCoords.xy * 0.5 + 0.5;
    if (projCoords.z > 1.0 || projCoords.z < 0.0 || projCoords.x < 0.0 || projCoords.x > 1.0 || projCoords.y < 0.0 || projCoords.y > 1.0) {
        return 1.0;
    }
    float shadow = 0.0;
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            vec2 offset = vec2(x, y) * texelSize;
            shadow += texture(shadowMap, vec3(projCoords.xy + offset, projCoords.z));
        }
    }
    return shadow / 9.0;
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(scene.viewPos.xyz - fragWorldPos);

    vec3 baseAlbedo = object.albedo.rgb;
    if (pc.nonTrivialSampling == 1) {
        vec2 uv1 = fragUV + vec2(sin(fragUV.y * 10.0 + pc.time * 2.0) * 0.04, cos(fragUV.x * 10.0 + pc.time * 2.0) * 0.04);
        vec2 uv2 = fragUV * 2.5 + vec2(pc.time * 0.1, pc.time * 0.05);
        vec3 col1 = texture(albedoMap, uv1).rgb;
        vec3 col2 = texture(albedoMap, uv2).rgb;
        vec3 colorModulation = 0.5 + 0.5 * cos(pc.time + vec3(0.0, 2.0, 4.0));
        baseAlbedo = mix(col1, col2, 0.5) * colorModulation;
    } else {
        baseAlbedo *= texture(albedoMap, fragUV).rgb;
    }

    float specMask = texture(specularMap, fragUV).r;
    vec3 emissiveGlow = texture(emissiveMap, fragUV).rgb;

    vec3 accumulatedLight = scene.ambientColor.rgb * baseAlbedo;

    float dirVisibility = (scene.enableDirShadow == 1) ? calculateShadow(dirShadowMap, fragPosDirLightSpace) : 1.0;
    vec3 L_dir = normalize(-scene.dirLightDir.xyz);
    float diff_dir = abs(dot(N, L_dir));
    vec3 diffuse_dir = diff_dir * scene.dirLightColor.rgb * baseAlbedo;
    vec3 H_dir = normalize(L_dir + V);
    float spec_dir = (diff_dir > 0.0) ? pow(max(dot(N, H_dir), 0.0), object.specular.w) : 0.0;
    vec3 specular_dir = spec_dir * scene.dirLightColor.rgb * object.specular.rgb * specMask;
    accumulatedLight += (diffuse_dir + specular_dir) * dirVisibility;

    for (int i = 0; i < scene.pointLightCount; ++i) {
        vec3 lightVec = pointLights[i].position.xyz - fragWorldPos;
        float dist = length(lightVec);
        float attenuation = 1.0 / max(dist * dist, 0.001);
        vec3 L = normalize(lightVec);
        float diff = max(dot(N, L), 0.0);
        vec3 diffuse = diff * pointLights[i].color.rgb * baseAlbedo;
        vec3 H = normalize(L + V);
        float spec = (diff > 0.0) ? pow(max(dot(N, H), 0.0), object.specular.w) : 0.0;
        vec3 specular = spec * pointLights[i].color.rgb * object.specular.rgb * specMask;
        accumulatedLight += (diffuse + specular) * attenuation;
    }

    for (int j = 0; j < scene.spotLightCount; ++j) {
        float spotVisibility = (j == 0 && scene.enableSpotShadow == 1) ? calculateShadow(spotShadowMap, fragPosSpotLightSpace) : 1.0;
        vec3 lightVec = spotLights[j].position.xyz - fragWorldPos;
        float dist = length(lightVec);
        float attenuation = 1.0 / max(dist * dist, 0.001);
        vec3 L = normalize(lightVec);
        float theta = dot(L, normalize(-spotLights[j].direction.xyz));
        float innerCutOff = spotLights[j].position.w;
        float outerCutOff = spotLights[j].direction.w;
        float epsilon = innerCutOff - outerCutOff;
        float spotFactor = clamp((theta - outerCutOff) / max(epsilon, 0.0001), 0.0, 1.0);
        float diff = max(dot(N, L), 0.0);
        vec3 diffuse = diff * spotLights[j].color.rgb * baseAlbedo;
        vec3 H = normalize(L + V);
        float spec = (diff > 0.0) ? pow(max(dot(N, H), 0.0), object.specular.w) : 0.0;
        vec3 specular = spec * spotLights[j].color.rgb * object.specular.rgb * specMask;
        accumulatedLight += (diffuse + specular) * attenuation * spotFactor * spotVisibility;
    }

    accumulatedLight += emissiveGlow;

    outColor = vec4(accumulatedLight, 1.0);
}
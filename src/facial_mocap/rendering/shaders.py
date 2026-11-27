"""GLSL 330 Core shaders with GPU TBO morph-target blending, procedural iris/pupil, and 3-point Blinn-Phong lighting."""

VERTEX_SHADER_330 = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;

uniform samplerBuffer uPosDeltas;
uniform samplerBuffer uNormDeltas;
uniform int uNumTargets;
uniform int uNumVerts;
uniform float uWeights[64];

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMat;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vLocalPos;

void main() {
    vec3 pos = aPos;
    vec3 nrm = aNormal;

    for (int k = 0; k < uNumTargets; ++k) {
        float w = uWeights[k];
        if (w > 0.0005) {
            int idx = k * uNumVerts + gl_VertexID;
            pos += w * texelFetch(uPosDeltas, idx).xyz;
            nrm += w * texelFetch(uNormDeltas, idx).xyz;
        }
    }
    nrm = normalize(nrm);

    vLocalPos = pos;
    vec4 worldPos = uModel * vec4(pos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = normalize(uNormalMat * nrm);
    gl_Position = uProj * uView * worldPos;
}
"""

FRAGMENT_SHADER_330 = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vLocalPos;

uniform vec3 uCameraPos;
uniform vec3 uDiffuseColor;
uniform vec3 uSpecularColor;
uniform float uShininess;
uniform int uShadingMode; // 0 = studio_skin, 1 = clay
uniform int uMeshKind;    // 0 = head/other, 1 = eye, 2 = teeth
uniform vec3 uEyeCenter;

out vec4 FragColor;

void main() {
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uCameraPos - vWorldPos);

    vec3 baseColor = (uShadingMode == 1) ? vec3(0.74, 0.75, 0.78) : uDiffuseColor;
    vec3 specColor = (uShadingMode == 1) ? vec3(0.25) : uSpecularColor;
    float shininess = uShininess;

    // Procedural cornea/iris/pupil shading for untextured eye meshes
    if (uShadingMode == 0 && uMeshKind == 1) {
        vec3 eyeDir = normalize(vLocalPos - uEyeCenter);
        float front = dot(eyeDir, vec3(0.0, 0.0, 1.0));
        if (front > 0.962) {
            // Pupil
            baseColor = vec3(0.03, 0.03, 0.04);
            specColor = vec3(0.95);
            shininess = 140.0;
        } else if (front > 0.892) {
            // Hazel-brown iris with subtle radial darkening toward limbus
            float t = (front - 0.892) / (0.962 - 0.892);
            vec3 outerIris = vec3(0.14, 0.09, 0.06);
            vec3 innerIris = vec3(0.38, 0.24, 0.12);
            baseColor = mix(outerIris, innerIris, t);
            specColor = vec3(0.90);
            shininess = 128.0;
        } else if (front > 0.872) {
            // Soft limbal ring
            baseColor = vec3(0.18, 0.16, 0.16);
            specColor = vec3(0.85);
            shininess = 110.0;
        } else {
            // Natural off-white sclera
            baseColor = vec3(0.93, 0.91, 0.90);
            specColor = vec3(0.75);
            shininess = 96.0;
        }
    }

    // 3-point studio lighting: warm key, cool fill, crisp rim
    vec3 keyDir  = normalize(vec3(0.45, 0.55, 0.90));
    vec3 fillDir = normalize(vec3(-0.75, 0.20, 0.55));
    vec3 rimDir  = normalize(vec3(0.0, 0.55, -0.85));

    vec3 keyColor  = vec3(1.00, 0.96, 0.92) * 0.88;
    vec3 fillColor = vec3(0.68, 0.80, 1.00) * 0.36;
    vec3 rimColor  = vec3(0.85, 0.92, 1.00) * 0.40;

    float diffKey  = max(dot(N, keyDir), 0.0);
    float diffFill = max(dot(N, fillDir), 0.0);

    vec3 Hkey = normalize(keyDir + V);
    float specKey = pow(max(dot(N, Hkey), 0.0), max(shininess, 4.0));

    // Rim Fresnel glow
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    float rimTerm = max(dot(N, rimDir), 0.0) * 0.5 + fresnel * 0.42;

    // Subtle hemisphere ambient
    vec3 ambient = mix(vec3(0.14, 0.14, 0.17), vec3(0.24, 0.22, 0.21), N.y * 0.5 + 0.5) * baseColor;

    float specScale = (uMeshKind == 1) ? 0.65 : 0.35;
    vec3 color = ambient
               + baseColor * (keyColor * diffKey + fillColor * diffFill)
               + specColor * keyColor * specKey * specScale
               + rimColor * rimTerm * 0.32;

    // Gamma correction
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
    FragColor = vec4(color, 1.0);
}
"""

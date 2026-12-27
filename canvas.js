// global variables
var canvas = null;
var bFullScreen = false;
var canvas_original_width;
var canvas_original_height;

// WebGPU related
var clear_color;
let device = null;
let context = null;
let queue = null;
let canvas_format = null;
let animationFrameId = null;
let perspective_projection_matrix = null;
let depth_texture = null;

// teapot
let texture_marble = null;
let sampler_marble = null;
let render_pipeline_teapot = null;
let buffer_Uniform_teapot = null;
let bindGroup_Uniform_teapot = null;
let bindGroup_marble_texture_and_sampler = null;
let bindGroupLayout_Uniform_teapot = null;
let buffer_teapot_position = null;
let buffer_teapot_normals = null;
let buffer_teapot_texcoord = null;
let buffer_teapot_elements = null;
let num_teapot_indices = 0;

// particle system
const MAX_PARTICLES = 262144;
let particles_per_unit_square = 80000.0;
let particle_size = 0.012;
let burn_speed = 0.05;
let ember_edge_width = 0.15;
// checkboxes from the right panel. I turn these on/off to see one step at a time
let ui_show_teapot = true;
let ui_rotate = true;
let ui_lighting = true;
let ui_texture = true;
let ui_pause = false;
let ui_visualize_mask = false;
let ui_discard = true;
let ui_ember = true;
let ui_spawn = true;
let ui_simulate = true;
let ui_draw_particles = true;
let ui_reverse = false;
let ui_applying_part = false;
let ui_time_scrubbing = false;
const PARTICLE_STRIDE = 64; // vec4 + vec4 + vec4 + 4 scalars
const WORKGROUP_SIZE = 64;
let particle_phase = 0;
let random_seed = 768976192;
let effect_time = 0.0;
let last_frame_time_ms = 0.0;
let last_frame_delta_time = 0.016;
let angle_teapot = 0.0;

let buffer_particle = [null, null];
let buffer_particle_count = [null, null];
let buffer_spawn_Uniform = null;
let buffer_sim_Uniform = null;
let buffer_util_reset_Uniform = null;
let buffer_util_publish_Uniform = null;
let buffer_render_Uniform = null;
let buffer_indirect_draw = null;

let compute_pipeline_spawn = null;
let compute_pipeline_sim = null;
let compute_pipeline_util = null;
let render_pipeline_particle = null;

let bindGroup_spawn = [null, null];
let bindGroup_sim = [null, null];
let bindGroup_util_reset = [null, null];
let bindGroup_util_publish = [null, null];
let bindGroup_util_publish_active = [null, null];
let bindGroup_particle_render = [null, null];
let bindGroup_particle_render_active = [null, null];

var light_ambient = new Float32Array([0.4, 0.4, 0.4, 1.0]);
var light_diffuse = new Float32Array([1.0, 1.0, 1.0, 1.0]);
var light_specular = new Float32Array([1.0, 1.0, 1.0, 1.0]);
var light_position = new Float32Array([100.0, 100.0, 100.0, 1.0]);
var material_ambient = new Float32Array([0.9, 0.5, 0.3, 1.0]);
var material_diffuse = new Float32Array([0.9, 0.5, 0.3, 1.0]);
var material_specular = new Float32Array([0.8, 0.8, 0.8, 1.0]);
var material_shininess = new Float32Array([0.0, 128.0, 0.0, 0.0]); // Android uses .y = 128

// One float is 4 bytes. One uint is 4 bytes.
// A matrix is 16 floats. A vector is 4 numbers.
// Teapot uniform:
// 3 matrices + 8 vectors = 48 + 32 floats = 80 floats
// then effectTime, burnSpeed, edgeWidth, emberStrength
// then effectFlags and viewFlags
const teapot_uniform_size = 368;
const spawn_uniform_size = 112; // matrix + a few floats/uints
const sim_uniform_size = 16;
const util_uniform_size = 16;
const render_uniform_size = 144; // view + projection + viewport
const count_buffer_size = 16;
const indirect_draw_size = 16;

// burning mask and hash helpers. Same as Android burning_mask.glsl
const burning_mask_wgsl =
    "fn Hash13(p3_in:vec3<f32>) -> f32\n" +
    "{\n" +
    "   var p3 = fract(p3_in * 0.1031);\n" +
    "   p3 = p3 + dot(p3, p3.yzx + 33.33);\n" +
    "   return fract((p3.x + p3.y) * p3.z);\n" +
    "}\n" +
    "\n" +
    "fn Noise3(p:vec3<f32>) -> f32\n" +
    "{\n" +
    "   let i = floor(p);\n" +
    "   var f = fract(p);\n" +
    "   f = f * f * (3.0 - 2.0 * f);\n" +
    "   let n000 = Hash13(i + vec3<f32>(0.0, 0.0, 0.0));\n" +
    "   let n100 = Hash13(i + vec3<f32>(1.0, 0.0, 0.0));\n" +
    "   let n010 = Hash13(i + vec3<f32>(0.0, 1.0, 0.0));\n" +
    "   let n110 = Hash13(i + vec3<f32>(1.0, 1.0, 0.0));\n" +
    "   let n001 = Hash13(i + vec3<f32>(0.0, 0.0, 1.0));\n" +
    "   let n101 = Hash13(i + vec3<f32>(1.0, 0.0, 1.0));\n" +
    "   let n011 = Hash13(i + vec3<f32>(0.0, 1.0, 1.0));\n" +
    "   let n111 = Hash13(i + vec3<f32>(1.0, 1.0, 1.0));\n" +
    "   let n00 = mix(n000, n100, f.x);\n" +
    "   let n10 = mix(n010, n110, f.x);\n" +
    "   let n01 = mix(n001, n101, f.x);\n" +
    "   let n11 = mix(n011, n111, f.x);\n" +
    "   let n0 = mix(n00, n10, f.y);\n" +
    "   let n1 = mix(n01, n11, f.y);\n" +
    "   return mix(n0, n1, f.z);\n" +
    "}\n" +
    "\n" +
    "fn Noise3_3(p:vec3<f32>) -> vec3<f32>\n" +
    "{\n" +
    "   return vec3<f32>(\n" +
    "       Noise3(p),\n" +
    "       Noise3(p + vec3<f32>(17.3, 9.1, 23.7)),\n" +
    "       Noise3(p + vec3<f32>(5.7, 31.2, 11.9)));\n" +
    "}\n" +
    "\n" +
    "fn GetBurningMask(positionOS_in:vec3<f32>, effectTime:f32, burnSpeed:f32, reverse:u32) -> f32\n" +
    "{\n" +
    "   var positionOS = positionOS_in * 1.4;\n" +
    "   var noise = vec3<f32>(0.0);\n" +
    "   positionOS = positionOS + 4.7386;\n" +
    "   noise = noise + Noise3_3(positionOS) * 0.75;\n" +
    "   noise = noise + Noise3_3(positionOS * 2.0 + 8.471) * 0.25;\n" +
    "   var threshold = fract(effectTime * burnSpeed);\n" +
    "   // reverse: threshold falls, so the teapot appears from empty\n" +
    "   if (reverse == 1u)\n" +
    "   {\n" +
    "       threshold = 1.0 - threshold;\n" +
    "   }\n" +
    "   return noise.r - threshold;\n" +
    "}\n" +
    "\n" +
    "fn HashUintToFloat01(n_in:u32) -> f32\n" +
    "{\n" +
    "   var n = n_in;\n" +
    "   n = (n ^ 61u) ^ (n >> 16u);\n" +
    "   n = n * 9u;\n" +
    "   n = n ^ (n >> 4u);\n" +
    "   n = n * 0x27d4eb2du;\n" +
    "   n = n ^ (n >> 15u);\n" +
    "   return f32(n) / 4294967295.0;\n" +
    "}\n" +
    "\n" +
    "fn HashUintToFloat2(n:u32) -> vec2<f32>\n" +
    "{\n" +
    "   return vec2<f32>(HashUintToFloat01(n), HashUintToFloat01(n + 0x9E3779B9u));\n" +
    "}\n";

const particle_struct_wgsl =
    "struct ParticleData\n" +
    "{\n" +
    "   positionWS:vec4<f32>,\n" +
    "   velocityWS:vec4<f32>,\n" +
    "   color:vec4<f32>,\n" +
    "   size:f32,\n" +
    "   lifetime:f32,\n" +
    "   time:f32,\n" +
    "   seed:u32,\n" +
    "};\n" +
    "\n" +
    "struct ParticleBuffer\n" +
    "{\n" +
    "   particles:array<ParticleData>,\n" +
    "};\n" +
    "\n" +
    "struct CountBuffer\n" +
    "{\n" +
    "   count:atomic<u32>,\n" +
    "};\n";

// GPUShaderModuleDescriptor
// Teapot vertex shader. Same idea as FBO_R2T.
const teapot_vertex_shader_source_code =
    "struct MyUniform\n" +
    "{\n" +
    "   modelMatrix:mat4x4<f32>,\n" +
    "   viewMatrix:mat4x4<f32>,\n" +
    "   projectionMatrix:mat4x4<f32>,\n" +
    "   lightAmbient:vec4<f32>,\n" +
    "   lightDiffuse:vec4<f32>,\n" +
    "   lightSpecular:vec4<f32>,\n" +
    "   materialAmbient:vec4<f32>,\n" +
    "   materialDiffuse:vec4<f32>,\n" +
    "   materialSpecular:vec4<f32>,\n" +
    "   materialShininess:vec4<f32>,\n" +
    "   lightPosition:vec4<f32>,\n" +
    "   effectTime:f32,\n" +
    "   burnSpeed:f32,\n" +
    "   edgeWidth:f32,\n" +
    "   emberStrength:f32,\n" +
    "   effectFlags:vec4<u32>,\n" +
    "   viewFlags:vec4<u32>,\n" +
    "};\n" +
    "\n" +
    "fn mat3FromMat4(m:mat4x4<f32>) -> mat3x3<f32>\n" +
    "{\n" +
    "   return mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);\n" +
    "}\n" +
    "\n" +
    "fn inverse3x3(m:mat3x3<f32>) -> mat3x3<f32>\n" +
    "{\n" +
    "   let determinant = m[0][0] * (m[1][1]*m[2][2] - m[2][1]*m[1][2]) - " +
    "                     m[1][0] * (m[0][1]*m[2][2] - m[2][1]*m[0][2]) + " +
    "                     m[2][0] * (m[0][1]*m[1][2] - m[1][1]*m[0][2]);\n" +
    "   let inverse_determinant = 1.0 / determinant;\n" +
    "   let column0 = vec3<f32>((m[1][1]*m[2][2] - m[2][1]*m[1][2]) * inverse_determinant, (m[2][1]*m[0][2] - m[0][1]*m[2][2]) * inverse_determinant, (m[0][1]*m[1][2] - m[1][1]*m[0][2]) * inverse_determinant);\n" +
    "   let column1 = vec3<f32>((m[2][0]*m[1][2] - m[1][0]*m[2][2]) * inverse_determinant, (m[0][0]*m[2][2] - m[2][0]*m[0][2]) * inverse_determinant, (m[1][0]*m[0][2] - m[0][0]*m[1][2]) * inverse_determinant);\n" +
    "   let column2 = vec3<f32>((m[1][0]*m[2][1] - m[2][0]*m[1][1]) * inverse_determinant, (m[2][0]*m[0][1] - m[0][0]*m[2][1]) * inverse_determinant, (m[0][0]*m[1][1] - m[1][0]*m[0][1]) * inverse_determinant);\n" +
    "   return mat3x3<f32>(column0, column1, column2);\n" +
    "}\n" +
    "\n" +
    "struct VertexOutput\n" +
    "{\n" +
    "   @builtin(position) out_position:vec4<f32>,\n" +
    "   @location(0) transformedNormal:vec3<f32>,\n" +
    "   @location(1) lightDirection:vec3<f32>,\n" +
    "   @location(2) viewVector:vec3<f32>,\n" +
    "   @location(3) texCoords:vec2<f32>,\n" +
    "   @location(4) positionOS:vec3<f32>,\n" +
    "}\n" +
    "\n" +
    "@group(0) @binding(0) var<uniform> myUniformData:MyUniform;\n" +
    "@vertex\n" +
    "fn main(@location(0) vPosition:vec3<f32>, @location(1) vNormal:vec3<f32>, @location(2) vTexCoord:vec2<f32>) -> VertexOutput\n" +
    "{\n" +
    "   var output:VertexOutput;\n" +
    "   let eyeCoordinates:vec4<f32> = myUniformData.viewMatrix * myUniformData.modelMatrix * vec4<f32>(vPosition, 1.0);\n" +
    "   let modelViewMatrix:mat3x3<f32> = mat3FromMat4(myUniformData.viewMatrix * myUniformData.modelMatrix);\n" +
    "   let normalMatrix:mat3x3<f32> = transpose(inverse3x3(modelViewMatrix));\n" +
    "   output.transformedNormal = normalize(normalMatrix * vNormal);\n" +
    "   output.lightDirection = normalize(myUniformData.lightPosition.xyz - eyeCoordinates.xyz);\n" +
    "   output.viewVector = normalize(-eyeCoordinates.xyz);\n" +
    "   output.out_position = myUniformData.projectionMatrix * eyeCoordinates;\n" +
    "   output.texCoords = vTexCoord;\n" +
    "   output.positionOS = vPosition;\n" +
    "   return output;\n" +
    "}\n";

// Teapot fragment shader.
// Phong lighting, marble texture, then burning mask / discard / ember.
const teapot_fragment_shader_source_code =
    "struct MyUniform\n" +
    "{\n" +
    "   modelMatrix:mat4x4<f32>,\n" +
    "   viewMatrix:mat4x4<f32>,\n" +
    "   projectionMatrix:mat4x4<f32>,\n" +
    "   lightAmbient:vec4<f32>,\n" +
    "   lightDiffuse:vec4<f32>,\n" +
    "   lightSpecular:vec4<f32>,\n" +
    "   materialAmbient:vec4<f32>,\n" +
    "   materialDiffuse:vec4<f32>,\n" +
    "   materialSpecular:vec4<f32>,\n" +
    "   materialShininess:vec4<f32>,\n" +
    "   lightPosition:vec4<f32>,\n" +
    "   effectTime:f32,\n" +
    "   burnSpeed:f32,\n" +
    "   edgeWidth:f32,\n" +
    "   emberStrength:f32,\n" +
    "   effectFlags:vec4<u32>,\n" +
    "   viewFlags:vec4<u32>,\n" +
    "};\n" +
    "\n" +
    "struct VertexOutput\n" +
    "{\n" +
    "   @builtin(position) out_position:vec4<f32>,\n" +
    "   @location(0) transformedNormal:vec3<f32>,\n" +
    "   @location(1) lightDirection:vec3<f32>,\n" +
    "   @location(2) viewVector:vec3<f32>,\n" +
    "   @location(3) texCoords:vec2<f32>,\n" +
    "   @location(4) positionOS:vec3<f32>,\n" +
    "}\n" +
    "\n" +
    "@group(0) @binding(0) var<uniform> myUniformData:MyUniform;\n" +
    "@group(1) @binding(0) var uMarbleTexture2D:texture_2d<f32>;\n" +
    "@group(1) @binding(1) var uMarbleSampler:sampler;\n" +
    "\n" +
    burning_mask_wgsl +
    "\n" +
    "@fragment\n" +
    "fn main(fragIn:VertexOutput) -> @location(0) vec4<f32>\n" +
    "{\n" +
    "   let normalized_transform_normal = normalize(fragIn.transformedNormal);\n" +
    "   let normalized_light_direction = normalize(fragIn.lightDirection);\n" +
    "   let normalized_viewer_vector = normalize(fragIn.viewVector);\n" +
    "   let ambientLight = myUniformData.lightAmbient.xyz * myUniformData.materialAmbient.xyz;\n" +
    "   let diffuseLight = myUniformData.lightDiffuse.xyz * myUniformData.materialDiffuse.xyz * max(dot(normalized_light_direction, normalized_transform_normal), 0.0);\n" +
    "   let reflection_vector = reflect(-normalized_light_direction, normalized_transform_normal);\n" +
    "   let specular = myUniformData.lightSpecular.xyz * myUniformData.materialSpecular.xyz * pow(max(dot(reflection_vector, normalized_viewer_vector), 0.0), myUniformData.materialShininess.y);\n" +
    "   let texColor = textureSample(uMarbleTexture2D, uMarbleSampler, fragIn.texCoords);\n" +
    "   var surface = vec3<f32>(0.9, 0.5, 0.3);\n" +
    "   if ((myUniformData.effectFlags.x == 1u) && (myUniformData.effectFlags.y == 1u))\n" +
    "   {\n" +
    "       surface = (ambientLight + diffuseLight + specular) * texColor.rgb;\n" +
    "   }\n" +
    "   else if (myUniformData.effectFlags.x == 1u)\n" +
    "   {\n" +
    "       surface = ambientLight + diffuseLight + specular;\n" +
    "   }\n" +
    "   else if (myUniformData.effectFlags.y == 1u)\n" +
    "   {\n" +
    "       surface = texColor.rgb;\n" +
    "   }\n" +
    "   // burning is composed as:\n" +
    "   // 1. burn value from noise and time\n" +
    "   // 2. if burn value < 0, discard the pixel\n" +
    "   // 3. if burn value is just above 0, mix ember colour\n" +
    "   let burningMask = GetBurningMask(fragIn.positionOS, myUniformData.effectTime, myUniformData.burnSpeed, myUniformData.viewFlags.z);\n" +
    "   if (myUniformData.viewFlags.x == 1u)\n" +
    "   {\n" +
    "       var maskColor = vec3<f32>(0.15, 0.75, 0.20);\n" +
    "       if (burningMask < 0.0)\n" +
    "       {\n" +
    "           maskColor = vec3<f32>(0.75, 0.12, 0.08);\n" +
    "       }\n" +
    "       else if (burningMask < myUniformData.edgeWidth)\n" +
    "       {\n" +
    "           maskColor = vec3<f32>(1.0, 0.75, 0.15);\n" +
    "       }\n" +
    "       return vec4<f32>(maskColor, 1.0);\n" +
    "   }\n" +
    "   if ((myUniformData.effectFlags.z == 1u) && (burningMask < 0.0))\n" +
    "   {\n" +
    "       discard;\n" +
    "   }\n" +
    "   if (myUniformData.effectFlags.w == 1u)\n" +
    "   {\n" +
    "       let edge = 1.0 - smoothstep(0.0, myUniformData.edgeWidth, burningMask);\n" +
    "       let emberColor = mix(vec3<f32>(1.0, 0.25, 0.0), vec3<f32>(1.0, 0.85, 0.2), edge);\n" +
    "       surface = mix(surface, emberColor, clamp(edge * myUniformData.emberStrength, 0.0, 1.0));\n" +
    "   }\n" +
    "   return vec4<f32>(surface, 1.0);\n" +
    "}\n";

// Spawn compute shader. One thread per teapot triangle.
const spawn_shader_source_code =
    particle_struct_wgsl +
    burning_mask_wgsl +
    "\n" +
    "struct SpawnParams\n" +
    "{\n" +
    "   localToWorld:mat4x4<f32>,\n" +
    "   deltaTime:f32,\n" +
    "   effectTime:f32,\n" +
    "   particlesPerUnitSquare:f32,\n" +
    "   indexCount:u32,\n" +
    "   randomSeed:u32,\n" +
    "   maxParticles:u32,\n" +
    "   burnSpeed:f32,\n" +
    "   particleSize:f32,\n" +
    "   reverse:u32,\n" +
    "};\n" +
    "\n" +
    "@group(0) @binding(0) var<uniform> uSpawn:SpawnParams;\n" +
    "@group(0) @binding(1) var<storage, read> positions:array<f32>;\n" +
    "@group(0) @binding(2) var<storage, read> normals:array<f32>;\n" +
    "@group(0) @binding(3) var<storage, read> indices:array<u32>;\n" +
    "@group(0) @binding(4) var<storage, read_write> activeParticles:ParticleBuffer;\n" +
    "@group(0) @binding(5) var<storage, read_write> activeCount:CountBuffer;\n" +
    "\n" +
    "fn GetVertexPosition(vertexIndex:u32) -> vec3<f32>\n" +
    "{\n" +
    "   let baseIndex = vertexIndex * 3u;\n" +
    "   return vec3<f32>(positions[baseIndex], positions[baseIndex + 1u], positions[baseIndex + 2u]);\n" +
    "}\n" +
    "\n" +
    "fn GetVertexNormal(vertexIndex:u32) -> vec3<f32>\n" +
    "{\n" +
    "   let baseIndex = vertexIndex * 3u;\n" +
    "   return vec3<f32>(normals[baseIndex], normals[baseIndex + 1u], normals[baseIndex + 2u]);\n" +
    "}\n" +
    "\n" +
    "fn GetTriangleArea(a:vec3<f32>, b:vec3<f32>, c:vec3<f32>) -> f32\n" +
    "{\n" +
    "   let ab = b - a;\n" +
    "   let ac = c - a;\n" +
    "   return 0.5 * sqrt(max(dot(ab, ab) * dot(ac, ac) - dot(ab, ac) * dot(ab, ac), 0.0));\n" +
    "}\n" +
    "\n" +
    "fn GetRandomBarycentric(seed:u32) -> vec3<f32>\n" +
    "{\n" +
    "   let random01 = HashUintToFloat2(seed + 0x3C6EF372u);\n" +
    "   let sqrtU = sqrt(random01.x);\n" +
    "   let b0 = 1.0 - sqrtU;\n" +
    "   let b1 = sqrtU * (1.0 - random01.y);\n" +
    "   let b2 = sqrtU * random01.y;\n" +
    "   return vec3<f32>(b0, b1, b2);\n" +
    "}\n" +
    "\n" +
    "@compute @workgroup_size(" + WORKGROUP_SIZE + ", 1, 1)\n" +
    "fn main(@builtin(global_invocation_id) gid:vec3<u32>)\n" +
    "{\n" +
    "   let triangleCount = uSpawn.indexCount / 3u;\n" +
    "   let triangleId = gid.x;\n" +
    "   if (triangleId >= triangleCount)\n" +
    "   {\n" +
    "       return;\n" +
    "   }\n" +
    "   let particleSeed = uSpawn.randomSeed + triangleId * 0x9E3779B9u;\n" +
    "   let triangleIndexOffset = triangleId * 3u;\n" +
    "   let positionOS_0 = GetVertexPosition(indices[triangleIndexOffset + 0u]);\n" +
    "   let positionOS_1 = GetVertexPosition(indices[triangleIndexOffset + 1u]);\n" +
    "   let positionOS_2 = GetVertexPosition(indices[triangleIndexOffset + 2u]);\n" +
    "   let normalOS_0 = GetVertexNormal(indices[triangleIndexOffset + 0u]);\n" +
    "   let normalOS_1 = GetVertexNormal(indices[triangleIndexOffset + 1u]);\n" +
    "   let normalOS_2 = GetVertexNormal(indices[triangleIndexOffset + 2u]);\n" +
    "   let positionWS_0 = (uSpawn.localToWorld * vec4<f32>(positionOS_0, 1.0)).xyz;\n" +
    "   let positionWS_1 = (uSpawn.localToWorld * vec4<f32>(positionOS_1, 1.0)).xyz;\n" +
    "   let positionWS_2 = (uSpawn.localToWorld * vec4<f32>(positionOS_2, 1.0)).xyz;\n" +
    "   let localToWorld3 = mat3x3<f32>(uSpawn.localToWorld[0].xyz, uSpawn.localToWorld[1].xyz, uSpawn.localToWorld[2].xyz);\n" +
    "   let normalWS_0 = normalize(localToWorld3 * normalOS_0);\n" +
    "   let normalWS_1 = normalize(localToWorld3 * normalOS_1);\n" +
    "   let normalWS_2 = normalize(localToWorld3 * normalOS_2);\n" +
    "   let triangleAreaWS = GetTriangleArea(positionWS_0, positionWS_1, positionWS_2);\n" +
    "   let spawnCountF = uSpawn.particlesPerUnitSquare * triangleAreaWS * uSpawn.deltaTime;\n" +
    "   let spawnCountFloor = floor(spawnCountF);\n" +
    "   let spawnCountFrac = spawnCountF - spawnCountFloor;\n" +
    "   var spawnCount = u32(spawnCountFloor);\n" +
    "   if (HashUintToFloat01(particleSeed + 0x97AD7039u) < spawnCountFrac)\n" +
    "   {\n" +
    "       spawnCount = spawnCount + 1u;\n" +
    "   }\n" +
    "   var seed = particleSeed;\n" +
    "   for (var i = 0u; i < spawnCount; i = i + 1u)\n" +
    "   {\n" +
    "       seed = seed + 0x3A3B7012u;\n" +
    "       let bar = GetRandomBarycentric(seed);\n" +
    "       let positionOS = bar.x * positionOS_0 + bar.y * positionOS_1 + bar.z * positionOS_2;\n" +
    "       let burningMask = GetBurningMask(positionOS, uSpawn.effectTime, uSpawn.burnSpeed, uSpawn.reverse);\n" +
    "       let probability = smoothstep(0.1, 0.0, burningMask) * smoothstep(-0.005, 0.0, burningMask);\n" +
    "       if (probability <= HashUintToFloat01(seed + 0x19A27E32u))\n" +
    "       {\n" +
    "           continue;\n" +
    "       }\n" +
    "       let positionWS = bar.x * positionWS_0 + bar.y * positionWS_1 + bar.z * positionWS_2;\n" +
    "       let normalWS = normalize(bar.x * normalWS_0 + bar.y * normalWS_1 + bar.z * normalWS_2);\n" +
    "       var particle:ParticleData;\n" +
    "       particle.positionWS = vec4<f32>(positionWS + normalWS * 0.02, 1.0);\n" +
    "       particle.velocityWS = vec4<f32>(normalWS, 0.0);\n" +
    "       particle.color = vec4<f32>(1.0, 0.85, 0.55, 1.0);\n" +
    "       particle.size = uSpawn.particleSize;\n" +
    "       particle.lifetime = mix(1.1, 5.0, HashUintToFloat01(seed + 0xC2B2AE35u));\n" +
    "       particle.time = 0.0;\n" +
    "       particle.seed = seed;\n" +
    "       let writeIndex = atomicAdd(&activeCount.count, 1u);\n" +
    "       if (writeIndex >= uSpawn.maxParticles)\n" +
    "       {\n" +
    "           return;\n" +
    "       }\n" +
    "       activeParticles.particles[writeIndex] = particle;\n" +
    "   }\n" +
    "}\n";

// Simulate compute shader. Move live sparks and drop the dead ones.
const sim_shader_source_code =
    particle_struct_wgsl +
    burning_mask_wgsl +
    "\n" +
    "struct SimParams\n" +
    "{\n" +
    "   deltaTime:f32,\n" +
    "   effectTime:f32,\n" +
    "   maxParticles:u32,\n" +
    "};\n" +
    "\n" +
    "@group(0) @binding(0) var<uniform> uSim:SimParams;\n" +
    "@group(0) @binding(1) var<storage, read_write> inCount:CountBuffer;\n" +
    "@group(0) @binding(2) var<storage, read> inParticles:ParticleBuffer;\n" +
    "@group(0) @binding(3) var<storage, read_write> outCount:CountBuffer;\n" +
    "@group(0) @binding(4) var<storage, read_write> outParticles:ParticleBuffer;\n" +
    "\n" +
    "@compute @workgroup_size(" + WORKGROUP_SIZE + ", 1, 1)\n" +
    "fn main(@builtin(global_invocation_id) gid:vec3<u32>)\n" +
    "{\n" +
    "   let count = atomicLoad(&inCount.count);\n" +
    "   let id = gid.x;\n" +
    "   if (id >= count)\n" +
    "   {\n" +
    "       return;\n" +
    "   }\n" +
    "   var particle = inParticles.particles[id];\n" +
    "   particle.time = particle.time + uSim.deltaTime;\n" +
    "   var normalizedTime = 1.01;\n" +
    "   if (particle.lifetime > 0.0)\n" +
    "   {\n" +
    "       normalizedTime = particle.time / particle.lifetime;\n" +
    "   }\n" +
    "   if (normalizedTime > 1.0)\n" +
    "   {\n" +
    "       return;\n" +
    "   }\n" +
    "   let noiseStrength = 4.0;\n" +
    "   let constantVelocity = vec3<f32>(1.2, 0.3, 0.1);\n" +
    "   let noiseUV = particle.positionWS.xyz * 1.5 + vec3<f32>(0.0, -uSim.effectTime * 1.0, 0.0);\n" +
    "   let noiseOffset = (Noise3_3(noiseUV) - 0.5) * noiseStrength;\n" +
    "   particle.positionWS = vec4<f32>(particle.positionWS.xyz + (constantVelocity + noiseOffset) * uSim.deltaTime * sqrt(normalizedTime), 1.0);\n" +
    "   particle.positionWS = vec4<f32>(particle.positionWS.xyz + particle.velocityWS.xyz * uSim.deltaTime * 0.1, 1.0);\n" +
    "   let writeIndex = atomicAdd(&outCount.count, 1u);\n" +
    "   if (writeIndex >= uSim.maxParticles)\n" +
    "   {\n" +
    "       return;\n" +
    "   }\n" +
    "   outParticles.particles[writeIndex] = particle;\n" +
    "}\n";

// Util compute shader. mode 0 resets the count, mode 1 copies count into the indirect draw.
const util_shader_source_code =
    "struct CountBuffer\n" +
    "{\n" +
    "   count:atomic<u32>,\n" +
    "};\n" +
    "\n" +
    "struct IndirectDraw\n" +
    "{\n" +
    "   vertexCount:u32,\n" +
    "   instanceCount:u32,\n" +
    "   firstVertex:u32,\n" +
    "   firstInstance:u32,\n" +
    "};\n" +
    "\n" +
    "struct UtilParams\n" +
    "{\n" +
    "   mode:u32,\n" +
    "};\n" +
    "\n" +
    "@group(0) @binding(0) var<uniform> uUtil:UtilParams;\n" +
    "@group(0) @binding(1) var<storage, read_write> outCount:CountBuffer;\n" +
    "@group(0) @binding(2) var<storage, read_write> indirect:IndirectDraw;\n" +
    "\n" +
    "@compute @workgroup_size(1, 1, 1)\n" +
    "fn main()\n" +
    "{\n" +
    "   if (uUtil.mode == 0u)\n" +
    "   {\n" +
    "       atomicStore(&outCount.count, 0u);\n" +
    "   }\n" +
    "   else\n" +
    "   {\n" +
    "       indirect.instanceCount = atomicLoad(&outCount.count);\n" +
    "   }\n" +
    "}\n";

// Particle vertex shader. WebGPU has no gl_PointSize, so I draw a small quad for each spark.
const particle_vertex_shader_source_code =
    particle_struct_wgsl +
    "\n" +
    "struct ParticleRenderParams\n" +
    "{\n" +
    "   viewMatrix:mat4x4<f32>,\n" +
    "   projectionMatrix:mat4x4<f32>,\n" +
    "   viewport:vec4<f32>,\n" +
    "};\n" +
    "\n" +
    "struct VertexOutput\n" +
    "{\n" +
    "   @builtin(position) out_position:vec4<f32>,\n" +
    "   @location(0) color:vec4<f32>,\n" +
    "   @location(1) uv:vec2<f32>,\n" +
    "};\n" +
    "\n" +
    "@group(0) @binding(0) var<uniform> uRender:ParticleRenderParams;\n" +
    "@group(0) @binding(1) var<storage, read> particles:ParticleBuffer;\n" +
    "\n" +
    "@vertex\n" +
    "fn main(@builtin(vertex_index) vertexIndex:u32, @builtin(instance_index) instanceIndex:u32) -> VertexOutput\n" +
    "{\n" +
    "   var corners = array<vec2<f32>, 6>(\n" +
    "       vec2<f32>(-0.5, -0.5),\n" +
    "       vec2<f32>( 0.5, -0.5),\n" +
    "       vec2<f32>(-0.5,  0.5),\n" +
    "       vec2<f32>(-0.5,  0.5),\n" +
    "       vec2<f32>( 0.5, -0.5),\n" +
    "       vec2<f32>( 0.5,  0.5));\n" +
    "   let corner = corners[vertexIndex];\n" +
    "   let particle = particles.particles[instanceIndex];\n" +
    "   var normalizedTime = 0.0;\n" +
    "   if (particle.lifetime > 0.0)\n" +
    "   {\n" +
    "       normalizedTime = clamp(particle.time / particle.lifetime, 0.0, 1.0);\n" +
    "   }\n" +
    "   var clipPos = uRender.projectionMatrix * uRender.viewMatrix * vec4<f32>(particle.positionWS.xyz, 1.0);\n" +
    "   let projScaleY = abs(uRender.projectionMatrix[1][1]);\n" +
    "   let pointDiameter = clamp(particle.size * projScaleY * uRender.viewport.y / max(clipPos.w, 0.0001), 1.0, 64.0);\n" +
    "   clipPos.x = clipPos.x + corner.x * pointDiameter * 2.0 / uRender.viewport.x * clipPos.w;\n" +
    "   clipPos.y = clipPos.y + corner.y * pointDiameter * 2.0 / uRender.viewport.y * clipPos.w;\n" +
    "   var output:VertexOutput;\n" +
    "   output.out_position = clipPos;\n" +
    "   output.color = particle.color;\n" +
    "   output.color.a = output.color.a * (1.0 - normalizedTime);\n" +
    "   output.uv = corner + vec2<f32>(0.5, 0.5);\n" +
    "   return output;\n" +
    "}\n";

const particle_fragment_shader_source_code =
    "@fragment\n" +
    "fn main(@location(0) color:vec4<f32>, @location(1) uv:vec2<f32>) -> @location(0) vec4<f32>\n" +
    "{\n" +
    "   let centered = uv - vec2<f32>(0.5, 0.5);\n" +
    "   let distSq = dot(centered, centered);\n" +
    "   if (distSq > 0.25)\n" +
    "   {\n" +
    "       discard;\n" +
    "   }\n" +
    "   let falloff = 1.0 - smoothstep(0.0, 0.25, distSq);\n" +
    "   let alpha = color.a * falloff;\n" +
    "   if (alpha <= 0.001)\n" +
    "   {\n" +
    "       discard;\n" +
    "   }\n" +
    "   return vec4<f32>(color.rgb, alpha);\n" +
    "}\n";

// Animation related
// to start animation : to have requestAnimationFrame() to be called cross-browser compatibe
var requestAnimationFrame = window.requestAnimationFrame ||
    window.webkitRequestAnimationFrame ||
    window.mozRequestAnimationFrame ||
    window.oRequestAnimationFrame ||
    window.msRequestAnimationFrame;

//to stop animation : have to call cancelAnimation frame
var cancelAnimationFrame = window.cancelAnimationFrame ||
    window.webkitCancelRequestAnimationFrame || window.webkitCancelAnimationFrame ||
    window.mozCancelRequestAnimationFrame || window.mozCancelAnimationFrame ||
    window.oCancelRequestAnimationFrame || window.oCancelAnimationFrame ||
    window.msCancelRequestAnimationFrame || window.msCancelAnimationFrame;

// onload function
async function main() {
    canvas = document.getElementById("AMC");
    if (!canvas)
        console.log("Obtaining canvas failed\n");
    else
        console.log("Obtained canvas successfully\n");

    canvas_original_width = canvas.width;
    canvas_original_height = canvas.height;

    // Register event handelers
    window.addEventListener("keydown", keyDown, false);
    window.addEventListener("click", mouseDown, false);
    window.addEventListener("resize", Resize, false);

    // Best practices for WebGPU during fullscreen
    document.addEventListener("fullscreenchange", onFullscreenChange, false);
    document.addEventListener("webkitfullscreenchange", onFullscreenChange, false); // Specially for apple

    // Initialize WebGPU

    // 1. Get GPU Interface.
    const gpu = navigator.gpu;
    if (gpu == null) {
        console.log("Obtaining navigator.gpu failed\n");
        console.log("WebGPU not Supported by this browser\n");

        // Use exception handelin in case the program does not give console messages due to "async" nature
        throw Error("WebGPU not Supported by this browser\n");
    }
    else {
        console.log("Obtained navigator.gpu successfully\n");
        console.log("WebGPU is Supported by this browser\n");
    }

    // 2. Get GPUAdapter object from GPU interface
    const adapter = await gpu.requestAdapter();
    if (adapter == null) {
        console.log("GPUAdapter requestAdapter() failed\n");

        // Use exception handelin in case the program does not give console messages due to "async" nature
        throw Error("GPUAdapter requestAdapter() failed\n");
    }
    else {
        console.log("GPUAdapter requestAdapter() obtained successfully\n");
    }

    // 3. Get GPUDevice Object fromGPUAdapter
    device = await adapter.requestDevice();
    if (device == null) {
        console.log("GPUDevice requestDevice() failed\n");

        // Use exception handelin in case the program does not give console messages due to "async" nature
        throw Error("GPUDevice requestDevice() failed\n");
    }
    else {
        console.log("GPUDevice requestDevice() obtained successfully\n");
    }

    // 4. Brower's device may Get Lost, Due to reset, due to switch off, SWITCH between iGPU and dGPU, or Disconnection
    //      In Such Circumstances we may not have caputrable error. So, register one generic handeler for uncapturable error with device
    device.addEventListener("uncapturederror", onUncapturedError);

    // If device is lost then roll back
    // Register a specific device lost handerler
    device.lost.then(onDeviceLost);

    // Call stub functions here
    await Initialize();
    setupDissolveUI();
    Resize();
    Display();
}

// Handelers
function onUncapturedError(event) {
    console.error("WebGPU UnCaptured Error : ", event.error.message);
}

function onDeviceLost(info) {
    console.warn("WebGPU Device Lost Reason : ", info.reason, " Message : ", info.message);
    device = null;
    queue = null;
    depth_texture = null;
    texture_marble = null;
    render_pipeline_teapot = null;
    render_pipeline_particle = null;
    compute_pipeline_spawn = null;
    compute_pipeline_sim = null;
    compute_pipeline_util = null;
}

function toggleFullScreen() {
    var fullscreen_element = document.fullscreenElement ||
        document.webkitFullscreenElement ||
        document.mozFullScreenElement ||
        document.msFullscreenElement ||
        null;

    if (fullscreen_element == null) {
        if (document.documentElement.requestFullscreen)
            document.documentElement.requestFullscreen();
        else if (document.documentElement.mozRequestFullScreen)
            document.documentElement.mozRequestFullScreen();
        else if (document.documentElement.webkitRequestFullScreen)
            document.documentElement.webkitRequestFullScreen();
        else if (document.documentElement.msRequestFullscreen)
            document.documentElement.msRequestFullscreen();
    } else {
        if (document.exitFullscreen)
            document.exitFullscreen();
        else if (document.mozCancelFullScreen)
            document.mozCancelFullScreen();
        else if (document.webkitExitFullscreen)
            document.webkitExitFullscreen();
        else if (document.msExitFullscreen)
            document.msExitFullscreen();
    }
}

function onFullscreenChange() {
    // Code
    var fullscreen_element = document.fullscreenElement ||
        document.webkitFullscreenElement ||
        document.mozFullScreenElement ||
        document.msFullscreenElement ||
        null;

    if (fullscreen_element != null) {
        bFullScreen = true;
    }
    else {
        bFullScreen = false;
    }

    // IMP: Call Resize here!!
    Resize();
}

// Stub functions
async function Initialize() {
    // Get GPU Queue object from Device
    queue = device.queue;
    console.log("WebGPU Queue is obtained Succesfully!!\n");

    // NOw get the WebGPU Context
    context = canvas.getContext("webgpu");
    if (context == null) {
        console.log("WebGPU Context failed\n");

        // Use exception handelin in case the program does not give console messages due to "async" nature
        throw Error("WebGPU Context failed\n");
    }
    else {
        console.log("WebGPU Context obtained successfully\n");
    }

    // 3. Get the preffered WebGPU color format for Canvas
    canvas_format = navigator.gpu.getPreferredCanvasFormat(); // this is a string representation
    // GPUTextureFormat

    // 4. Configure the canvas by using this obtained format to become functionable and suit our needs
    const canvas_configuration =
    {
        device: device,
        format: canvas_format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
        alphaMode: "opaque"
    };

    context.configure(canvas_configuration);
    console.log("Canvas Configuration for WebGPU is done with format: ", canvas_format, "\n");

    // 5. Define the clear color
    clear_color = { r: 0.75, g: 0.75, b: 0.75, a: 1.0 }; // light grey background

    /* Create Vertex Shader Module */
    // GPUShaderModuleDescriptor:type
    const teapot_shaderModule_vertexDescriptor =
    {
        code: teapot_vertex_shader_source_code,
    };

    // GPUShaderModule
    const shaderModule_teapot_vertex = device.createShaderModule(teapot_shaderModule_vertexDescriptor);
    /* Create fragment Shader Module */
    const shaderModule_teapot_fragment = device.createShaderModule({ code: teapot_fragment_shader_source_code });

    // compute and particle shaders
    const shaderModule_spawn = device.createShaderModule({ code: spawn_shader_source_code });
    const shaderModule_sim = device.createShaderModule({ code: sim_shader_source_code });
    const shaderModule_util = device.createShaderModule({ code: util_shader_source_code });
    const shaderModule_particle_vertex = device.createShaderModule({ code: particle_vertex_shader_source_code });
    const shaderModule_particle_fragment = device.createShaderModule({ code: particle_fragment_shader_source_code });

    // teapot mesh from Teapot.js, same as FBO_R2T
    const teapot = new Mesh();
    teapot.allocate(teapotVertexCount);
    for (let index = 0; index < teapotVertexCount; index = index + 3) {
        const single_vertex = [
            [teapotPositions[(index + 0) * 3 + 0], teapotPositions[(index + 0) * 3 + 1], teapotPositions[(index + 0) * 3 + 2]],
            [teapotPositions[(index + 1) * 3 + 0], teapotPositions[(index + 1) * 3 + 1], teapotPositions[(index + 1) * 3 + 2]],
            [teapotPositions[(index + 2) * 3 + 0], teapotPositions[(index + 2) * 3 + 1], teapotPositions[(index + 2) * 3 + 2]]
        ];
        const single_normal = [
            [teapotNormals[(index + 0) * 3 + 0], teapotNormals[(index + 0) * 3 + 1], teapotNormals[(index + 0) * 3 + 2]],
            [teapotNormals[(index + 1) * 3 + 0], teapotNormals[(index + 1) * 3 + 1], teapotNormals[(index + 1) * 3 + 2]],
            [teapotNormals[(index + 2) * 3 + 0], teapotNormals[(index + 2) * 3 + 1], teapotNormals[(index + 2) * 3 + 2]]
        ];
        const single_texcoord = [
            [teapotTexCoords[(index + 0) * 2 + 0], teapotTexCoords[(index + 0) * 2 + 1]],
            [teapotTexCoords[(index + 1) * 2 + 0], teapotTexCoords[(index + 1) * 2 + 1]],
            [teapotTexCoords[(index + 2) * 2 + 0], teapotTexCoords[(index + 2) * 2 + 1]]
        ];
        teapot.addTriangle(single_vertex, single_normal, single_texcoord);
    }

    num_teapot_indices = teapot.getIndexCount();
    const teapot_mesh_data = teapot.getMeshData();
    const teapot_indices_u32 = new Uint32Array(teapot_mesh_data.indicesArray.length);
    teapot_indices_u32.set(teapot_mesh_data.indicesArray);

    buffer_teapot_position = createStorageVertexBuffer(teapot_mesh_data.verticesArray);
    buffer_teapot_normals = createStorageVertexBuffer(teapot_mesh_data.normalsArray);
    buffer_teapot_texcoord = createVertexBuffer(teapot_mesh_data.texCoordsArray);
    buffer_teapot_elements = createStorageIndexBuffer(teapot_indices_u32);

    texture_marble = await loadTexture("marble.png");
    sampler_marble = device.createSampler({
        magFilter: "linear",
        minFilter: "linear",
        mipmapFilter: "linear",
        addressModeU: "repeat",
        addressModeV: "repeat",
    });

    bindGroupLayout_Uniform_teapot = device.createBindGroupLayout({
        entries: [{
            binding: 0,
            visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
            buffer: { type: "uniform" },
        }],
    });

    const bindGroupLayout_marble_texture_and_sampler = createBindgroupLayoutForTextureAndSampler(
        "float", "2d", false, 0, GPUShaderStage.FRAGMENT, "filtering", 1, GPUShaderStage.FRAGMENT
    );

    const pipelineLayout_teapot = device.createPipelineLayout({
        bindGroupLayouts: [bindGroupLayout_Uniform_teapot, bindGroupLayout_marble_texture_and_sampler],
    });

    buffer_Uniform_teapot = device.createBuffer({
        size: teapot_uniform_size,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    bindGroup_Uniform_teapot = device.createBindGroup({
        layout: bindGroupLayout_Uniform_teapot,
        entries: [{ binding: 0, resource: { buffer: buffer_Uniform_teapot } }],
    });

    bindGroup_marble_texture_and_sampler = createBindGroupForTextureAndSampler(
        0, texture_marble, 1, sampler_marble, bindGroupLayout_marble_texture_and_sampler
    );

    const teapot_position_vertex_buffer_layout = {
        attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
        arrayStride: 12,
        stepMode: "vertex",
    };
    const teapot_normal_vertex_buffer_layout = {
        attributes: [{ shaderLocation: 1, offset: 0, format: "float32x3" }],
        arrayStride: 12,
        stepMode: "vertex",
    };
    const teapot_texcoord_vertex_buffer_layout = {
        attributes: [{ shaderLocation: 2, offset: 0, format: "float32x2" }],
        arrayStride: 8,
        stepMode: "vertex",
    };

    render_pipeline_teapot = device.createRenderPipeline({
        layout: pipelineLayout_teapot,
        vertex: {
            module: shaderModule_teapot_vertex,
            entryPoint: "main",
            buffers: [teapot_position_vertex_buffer_layout, teapot_normal_vertex_buffer_layout, teapot_texcoord_vertex_buffer_layout],
        },
        fragment: {
            module: shaderModule_teapot_fragment,
            entryPoint: "main",
            targets: [{ format: canvas_format }],
        },
        primitive: {
            frontFace: "cw",
            cullMode: "none",
            topology: "triangle-list",
        },
        depthStencil: {
            depthWriteEnabled: true,
            depthCompare: "less-equal",
            format: "depth24plus-stencil8",
        },
    });

    // two particle buffers, swapped every frame
    const particleBufferSize = MAX_PARTICLES * PARTICLE_STRIDE;
    for (let i = 0; i < 2; i++) {
        buffer_particle[i] = device.createBuffer({
            size: particleBufferSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        buffer_particle_count[i] = device.createBuffer({
            size: count_buffer_size,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        queue.writeBuffer(buffer_particle_count[i], 0, new Uint32Array([0, 0, 0, 0]));
    }

    buffer_spawn_Uniform = device.createBuffer({ size: spawn_uniform_size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffer_sim_Uniform = device.createBuffer({ size: sim_uniform_size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffer_util_reset_Uniform = device.createBuffer({ size: util_uniform_size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffer_util_publish_Uniform = device.createBuffer({ size: util_uniform_size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    queue.writeBuffer(buffer_util_reset_Uniform, 0, new Uint32Array([0, 0, 0, 0]));
    queue.writeBuffer(buffer_util_publish_Uniform, 0, new Uint32Array([1, 0, 0, 0]));
    buffer_render_Uniform = device.createBuffer({ size: render_uniform_size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffer_indirect_draw = device.createBuffer({
        size: indirect_draw_size,
        usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    queue.writeBuffer(buffer_indirect_draw, 0, new Uint32Array([6, 0, 0, 0]));

    const bindGroupLayout_spawn = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
    });
    const bindGroupLayout_sim = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
    });
    const bindGroupLayout_util = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
    });
    const bindGroupLayout_particle_render = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        ],
    });

    const pipelineLayout_spawn = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout_spawn] });
    const pipelineLayout_sim = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout_sim] });
    const pipelineLayout_util = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout_util] });
    const pipelineLayout_particle = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout_particle_render] });

    compute_pipeline_spawn = device.createComputePipeline({
        layout: pipelineLayout_spawn,
        compute: { module: shaderModule_spawn, entryPoint: "main" },
    });
    compute_pipeline_sim = device.createComputePipeline({
        layout: pipelineLayout_sim,
        compute: { module: shaderModule_sim, entryPoint: "main" },
    });
    compute_pipeline_util = device.createComputePipeline({
        layout: pipelineLayout_util,
        compute: { module: shaderModule_util, entryPoint: "main" },
    });

    render_pipeline_particle = device.createRenderPipeline({
        layout: pipelineLayout_particle,
        vertex: {
            module: shaderModule_particle_vertex,
            entryPoint: "main",
        },
        fragment: {
            module: shaderModule_particle_fragment,
            entryPoint: "main",
            targets: [{
                format: canvas_format,
                blend: {
                    color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
                    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
                },
            }],
        },
        primitive: {
            topology: "triangle-list",
            cullMode: "none",
        },
        depthStencil: {
            depthWriteEnabled: false,
            depthCompare: "less-equal",
            format: "depth24plus-stencil8",
        },
    });

    for (let phase = 0; phase < 2; phase++) {
        const active = phase;
        const output = 1 - phase;

        bindGroup_spawn[phase] = device.createBindGroup({
            layout: bindGroupLayout_spawn,
            entries: [
                { binding: 0, resource: { buffer: buffer_spawn_Uniform } },
                { binding: 1, resource: { buffer: buffer_teapot_position } },
                { binding: 2, resource: { buffer: buffer_teapot_normals } },
                { binding: 3, resource: { buffer: buffer_teapot_elements } },
                { binding: 4, resource: { buffer: buffer_particle[active] } },
                { binding: 5, resource: { buffer: buffer_particle_count[active] } },
            ],
        });

        bindGroup_sim[phase] = device.createBindGroup({
            layout: bindGroupLayout_sim,
            entries: [
                { binding: 0, resource: { buffer: buffer_sim_Uniform } },
                { binding: 1, resource: { buffer: buffer_particle_count[active] } },
                { binding: 2, resource: { buffer: buffer_particle[active] } },
                { binding: 3, resource: { buffer: buffer_particle_count[output] } },
                { binding: 4, resource: { buffer: buffer_particle[output] } },
            ],
        });

        bindGroup_util_reset[phase] = device.createBindGroup({
            layout: bindGroupLayout_util,
            entries: [
                { binding: 0, resource: { buffer: buffer_util_reset_Uniform } },
                { binding: 1, resource: { buffer: buffer_particle_count[output] } },
                { binding: 2, resource: { buffer: buffer_indirect_draw } },
            ],
        });

        bindGroup_util_publish[phase] = device.createBindGroup({
            layout: bindGroupLayout_util,
            entries: [
                { binding: 0, resource: { buffer: buffer_util_publish_Uniform } },
                { binding: 1, resource: { buffer: buffer_particle_count[output] } },
                { binding: 2, resource: { buffer: buffer_indirect_draw } },
            ],
        });

        bindGroup_particle_render[phase] = device.createBindGroup({
            layout: bindGroupLayout_particle_render,
            entries: [
                { binding: 0, resource: { buffer: buffer_render_Uniform } },
                { binding: 1, resource: { buffer: buffer_particle[output] } },
            ],
        });

        bindGroup_util_publish_active[phase] = device.createBindGroup({
            layout: bindGroupLayout_util,
            entries: [
                { binding: 0, resource: { buffer: buffer_util_publish_Uniform } },
                { binding: 1, resource: { buffer: buffer_particle_count[active] } },
                { binding: 2, resource: { buffer: buffer_indirect_draw } },
            ],
        });

        bindGroup_particle_render_active[phase] = device.createBindGroup({
            layout: bindGroupLayout_particle_render,
            entries: [
                { binding: 0, resource: { buffer: buffer_render_Uniform } },
                { binding: 1, resource: { buffer: buffer_particle[active] } },
            ],
        });
    }

    perspective_projection_matrix = mat4.create();
    last_frame_time_ms = performance.now();
    console.log("Dissolve Initialize complete. indices =", num_teapot_indices, "\n");
}

function createVertexBuffer(_vertexData) {
    const buffer = device.createBuffer({
        size: _vertexData.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    queue.writeBuffer(buffer, 0, _vertexData, 0, _vertexData.length);
    return buffer;
}

function createStorageVertexBuffer(_vertexData) {
    const buffer = device.createBuffer({
        size: _vertexData.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    queue.writeBuffer(buffer, 0, _vertexData, 0, _vertexData.length);
    return buffer;
}

function createStorageIndexBuffer(_indexData) {
    const buffer = device.createBuffer({
        size: _indexData.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    queue.writeBuffer(buffer, 0, _indexData, 0, _indexData.length);
    return buffer;
}

function Resize() {
    // Code
    // leave room for the right side panel
    canvas.width = window.innerWidth - 340;
    canvas.height = window.innerHeight;
    if (canvas.width < 1) {
        canvas.width = 1;
    }
    if (canvas.height < 1) {
        canvas.height = 1;
    }

    // Depth Texture
    if (device != null) {
        if (depth_texture != null) {
            depth_texture.destroy();
            depth_texture = null;
        }

        // to Create Depth Texture, we need depth texture descriptor
        const depth_texture_descriptor = {
            size: [canvas.width, canvas.height, 1],
            dimension: "2d",
            format: "depth24plus-stencil8",
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        };

        // now create the depth texture using above descriptor
        depth_texture = device.createTexture(depth_texture_descriptor);
    }

    // Iniialize Perspective
    mat4.perspective(perspective_projection_matrix, 45.0 * Math.PI / 180.0, parseFloat(canvas.width) / parseFloat(canvas.height), 0.1, 100.0);
}

function UpdateUniformBuffers(modelMatrix, viewMatrix) {
    // teapot uniform. Indices are in floats / uints, not bytes.
    const teapotUniform = new ArrayBuffer(teapot_uniform_size);
    const teapotF32 = new Float32Array(teapotUniform);
    teapotF32.set(modelMatrix, 0);
    teapotF32.set(viewMatrix, 16);
    teapotF32.set(perspective_projection_matrix, 32);
    teapotF32.set(light_ambient, 48);
    teapotF32.set(light_diffuse, 52);
    teapotF32.set(light_specular, 56);
    teapotF32.set(material_ambient, 60);
    teapotF32.set(material_diffuse, 64);
    teapotF32.set(material_specular, 68);
    teapotF32.set(material_shininess, 72);
    teapotF32.set(light_position, 76);
    teapotF32[80] = effect_time;
    teapotF32[81] = burn_speed;
    teapotF32[82] = ember_edge_width;
    teapotF32[83] = 2.5; // ember strength
    const teapotU32 = new Uint32Array(teapotUniform);
    // same idea as keyFlags in FBO_R2T
    if (ui_lighting == true) {
        teapotU32[84] = 1; // effectFlags.x
    }
    else {
        teapotU32[84] = 0;
    }
    if (ui_texture == true) {
        teapotU32[85] = 1; // effectFlags.y
    }
    else {
        teapotU32[85] = 0;
    }
    if (ui_discard == true) {
        teapotU32[86] = 1; // effectFlags.z
    }
    else {
        teapotU32[86] = 0;
    }
    if (ui_ember == true) {
        teapotU32[87] = 1; // effectFlags.w
    }
    else {
        teapotU32[87] = 0;
    }
    if (ui_visualize_mask == true) {
        teapotU32[88] = 1; // viewFlags.x
    }
    else {
        teapotU32[88] = 0;
    }
    if (ui_show_teapot == true) {
        teapotU32[89] = 1;
    }
    else {
        teapotU32[89] = 0;
    }
    if (ui_reverse == true) {
        teapotU32[90] = 1; // viewFlags.z. reverse appear
    }
    else {
        teapotU32[90] = 0;
    }
    queue.writeBuffer(buffer_Uniform_teapot, 0, teapotUniform);

    // spawn uniform
    const spawnUniform = new ArrayBuffer(spawn_uniform_size);
    const spawnF32 = new Float32Array(spawnUniform);
    const spawnU32 = new Uint32Array(spawnUniform);
    spawnF32.set(modelMatrix, 0);
    spawnF32[16] = last_frame_delta_time;
    spawnF32[17] = effect_time;
    spawnF32[18] = particles_per_unit_square;
    spawnU32[19] = num_teapot_indices;
    spawnU32[20] = random_seed;
    spawnU32[21] = MAX_PARTICLES;
    spawnF32[22] = burn_speed;
    spawnF32[23] = particle_size;
    if (ui_reverse == true) {
        spawnU32[24] = 1;
    }
    else {
        spawnU32[24] = 0;
    }
    queue.writeBuffer(buffer_spawn_Uniform, 0, spawnUniform);
    random_seed = (random_seed + 0x9E3779B9) >>> 0;

    const simUniform = new ArrayBuffer(sim_uniform_size);
    const simF32 = new Float32Array(simUniform);
    const simU32 = new Uint32Array(simUniform);
    simF32[0] = last_frame_delta_time;
    simF32[1] = effect_time;
    simU32[2] = MAX_PARTICLES;
    queue.writeBuffer(buffer_sim_Uniform, 0, simUniform);

    const renderUniform = new ArrayBuffer(render_uniform_size);
    const renderF32 = new Float32Array(renderUniform);
    renderF32.set(viewMatrix, 0);
    renderF32.set(perspective_projection_matrix, 16);
    renderF32[32] = canvas.width;
    renderF32[33] = canvas.height;
    queue.writeBuffer(buffer_render_Uniform, 0, renderUniform);
}

function Display() {
    // Device may be lost. Initialization may Not be Done YET
    if (device == null) {
        return;
    }

    const now = performance.now();
    last_frame_delta_time = (now - last_frame_time_ms) / 1000.0;
    if (last_frame_delta_time > 0.05) {
        last_frame_delta_time = 0.05;
    }
    last_frame_time_ms = now;

    if (ui_rotate) {
        angle_teapot = angle_teapot + 0.05;
        if (angle_teapot >= 360.0) {
            angle_teapot = angle_teapot - 360.0;
        }
    }

    const modelMatrix = mat4.create();
    const viewMatrix = mat4.create();
    mat4.translate(modelMatrix, modelMatrix, [0.0, 0.0, -3.5]);
    mat4.rotateY(modelMatrix, modelMatrix, angle_teapot * Math.PI / 180.0);

    UpdateUniformBuffers(modelMatrix, viewMatrix);

    // 1. Get Command Encoder from Device. Create it per frame in Display()
    const commandEncoder = device.createCommandEncoder();
    const triangleCount = num_teapot_indices / 3;
    const spawnGroups = Math.ceil(triangleCount / WORKGROUP_SIZE);
    const simGroups = Math.ceil(MAX_PARTICLES / WORKGROUP_SIZE);

    let computePass = null;

    // spawn new sparks into the current particle buffer
    if (ui_spawn) {
        computePass = commandEncoder.beginComputePass();
        computePass.setPipeline(compute_pipeline_spawn);
        computePass.setBindGroup(0, bindGroup_spawn[particle_phase]);
        computePass.dispatchWorkgroups(spawnGroups, 1, 1);
        computePass.end();
    }

    if (ui_simulate) {
        // reset the output count
        computePass = commandEncoder.beginComputePass();
        computePass.setPipeline(compute_pipeline_util);
        computePass.setBindGroup(0, bindGroup_util_reset[particle_phase]);
        computePass.dispatchWorkgroups(1, 1, 1);
        computePass.end();

        // simulate and write live sparks into the other buffer
        computePass = commandEncoder.beginComputePass();
        computePass.setPipeline(compute_pipeline_sim);
        computePass.setBindGroup(0, bindGroup_sim[particle_phase]);
        computePass.dispatchWorkgroups(simGroups, 1, 1);
        computePass.end();

        // copy live count into the indirect draw buffer
        computePass = commandEncoder.beginComputePass();
        computePass.setPipeline(compute_pipeline_util);
        computePass.setBindGroup(0, bindGroup_util_publish[particle_phase]);
        computePass.dispatchWorkgroups(1, 1, 1);
        computePass.end();
    }
    else {
        computePass = commandEncoder.beginComputePass();
        computePass.setPipeline(compute_pipeline_util);
        computePass.setBindGroup(0, bindGroup_util_publish_active[particle_phase]);
        computePass.dispatchWorkgroups(1, 1, 1);
        computePass.end();
    }

    const renderpassEncoder = commandEncoder.beginRenderPass({
        colorAttachments: [{
            view: context.getCurrentTexture().createView(),
            clearValue: clear_color,
            loadOp: "clear",
            storeOp: "store",
        }],
        depthStencilAttachment: {
            view: depth_texture.createView(),
            depthClearValue: 1.0,
            depthLoadOp: "clear",
            depthStoreOp: "store",
            stencilClearValue: 0,
            stencilLoadOp: "clear",
            stencilStoreOp: "store",
        },
    });

    renderpassEncoder.setViewport(0, 0, canvas.width, canvas.height, 0, 1);
    renderpassEncoder.setScissorRect(0, 0, canvas.width, canvas.height);

    if (ui_show_teapot) {
        renderpassEncoder.setPipeline(render_pipeline_teapot);
        renderpassEncoder.setVertexBuffer(0, buffer_teapot_position);
        renderpassEncoder.setVertexBuffer(1, buffer_teapot_normals);
        renderpassEncoder.setVertexBuffer(2, buffer_teapot_texcoord);
        renderpassEncoder.setIndexBuffer(buffer_teapot_elements, "uint32");
        renderpassEncoder.setBindGroup(0, bindGroup_Uniform_teapot);
        renderpassEncoder.setBindGroup(1, bindGroup_marble_texture_and_sampler);
        renderpassEncoder.drawIndexed(num_teapot_indices);
    }

    if (ui_draw_particles) {
        renderpassEncoder.setPipeline(render_pipeline_particle);
        if (ui_simulate) {
            renderpassEncoder.setBindGroup(0, bindGroup_particle_render[particle_phase]);
        }
        else {
            renderpassEncoder.setBindGroup(0, bindGroup_particle_render_active[particle_phase]);
        }
        renderpassEncoder.drawIndirect(buffer_indirect_draw, 0);
    }
    renderpassEncoder.end();

    // Submit Command encoder to the queue
    queue.submit([commandEncoder.finish()]);

    if (ui_simulate) {
        particle_phase = 1 - particle_phase; // swap the two particle buffers
    }
    // Animation Loop
    animationFrameId = requestAnimationFrame(Display);
    Update();
    updateUIReadout();
}

function Update() {
    if (ui_pause == false && ui_time_scrubbing == false) {
        effect_time = effect_time + last_frame_delta_time;
    }
}

function UnInitialize() {
    if (animationFrameId != null) {
        cancelAnimationFrame(animationFrameId);
        animationFrameId = null;
    }

    if (context != null) {
        context.unconfigure();
        context = null;
    }

    if (depth_texture != null) {
        depth_texture.destroy();
        depth_texture = null;
    }
    if (texture_marble != null) {
        texture_marble.destroy();
        texture_marble = null;
    }
    if (buffer_teapot_position != null) {
        buffer_teapot_position.destroy();
        buffer_teapot_position = null;
    }
    if (buffer_teapot_normals != null) {
        buffer_teapot_normals.destroy();
        buffer_teapot_normals = null;
    }
    if (buffer_teapot_texcoord != null) {
        buffer_teapot_texcoord.destroy();
        buffer_teapot_texcoord = null;
    }
    if (buffer_teapot_elements != null) {
        buffer_teapot_elements.destroy();
        buffer_teapot_elements = null;
    }
    if (buffer_Uniform_teapot != null) {
        buffer_Uniform_teapot.destroy();
        buffer_Uniform_teapot = null;
    }
    if (buffer_particle[0] != null) {
        buffer_particle[0].destroy();
        buffer_particle[0] = null;
    }
    if (buffer_particle[1] != null) {
        buffer_particle[1].destroy();
        buffer_particle[1] = null;
    }
    if (buffer_particle_count[0] != null) {
        buffer_particle_count[0].destroy();
        buffer_particle_count[0] = null;
    }
    if (buffer_particle_count[1] != null) {
        buffer_particle_count[1].destroy();
        buffer_particle_count[1] = null;
    }
    if (buffer_spawn_Uniform != null) {
        buffer_spawn_Uniform.destroy();
        buffer_spawn_Uniform = null;
    }
    if (buffer_sim_Uniform != null) {
        buffer_sim_Uniform.destroy();
        buffer_sim_Uniform = null;
    }
    if (buffer_util_reset_Uniform != null) {
        buffer_util_reset_Uniform.destroy();
        buffer_util_reset_Uniform = null;
    }
    if (buffer_util_publish_Uniform != null) {
        buffer_util_publish_Uniform.destroy();
        buffer_util_publish_Uniform = null;
    }
    if (buffer_render_Uniform != null) {
        buffer_render_Uniform.destroy();
        buffer_render_Uniform = null;
    }
    if (buffer_indirect_draw != null) {
        buffer_indirect_draw.destroy();
        buffer_indirect_draw = null;
    }

    if (device != null) {
        device.destroy();
        device = null;
    }

    queue = null;
    perspective_projection_matrix = null;
    console.log("UnInitialize Complete.");
}

// Event Handeler
function keyDown(event) {
    // event.keyCode is depricated!
    switch (event.key) {
        case "Escape":
            UnInitialize();
            window.close();// May not behave as required accross browsers!
            break;
        case "f":
        case "F":
            toggleFullScreen();
            break;
        default:
            break;
    }
}

function mouseDown() {
}

function resetParticles() {
    // Code
    if (queue == null) {
        return;
    }
    var zeroCount = new Uint32Array([0, 0, 0, 0]);
    queue.writeBuffer(buffer_particle_count[0], 0, zeroCount);
    queue.writeBuffer(buffer_particle_count[1], 0, zeroCount);
    queue.writeBuffer(buffer_indirect_draw, 0, new Uint32Array([6, 0, 0, 0]));
}

function applyShowPart(stage) {
    // Code
    if (stage == "custom") {
        return;
    }

    ui_applying_part = true;

    // start from teapot only, then add one more part
    ui_show_teapot = true;
    ui_rotate = true;
    ui_lighting = false;
    ui_texture = false;
    ui_visualize_mask = false;
    ui_discard = false;
    ui_ember = false;
    ui_spawn = false;
    ui_simulate = false;
    ui_draw_particles = false;
    ui_reverse = false;

    if (stage != "teapot") {
        ui_lighting = true;
    }
    if (stage != "teapot" && stage != "light") {
        ui_texture = true;
    }
    if (stage == "mask") {
        ui_visualize_mask = true;
    }
    if (stage == "discard" || stage == "ember" || stage == "spawn" || stage == "sim" || stage == "full" || stage == "reverse") {
        ui_discard = true;
    }
    if (stage == "ember" || stage == "spawn" || stage == "sim" || stage == "full" || stage == "reverse") {
        ui_ember = true;
    }
    if (stage == "spawn" || stage == "sim" || stage == "full" || stage == "reverse") {
        ui_spawn = true;
        ui_draw_particles = true;
    }
    if (stage == "sim" || stage == "full" || stage == "reverse") {
        ui_simulate = true;
    }
    if (stage == "reverse") {
        ui_reverse = true;
        effect_time = 0.0;
    }

    document.getElementById("ui_stage").value = stage;
    updateCheckboxesFromFlags();
    resetParticles();
    // checkbox updates can fire change after this function returns
    requestAnimationFrame(function () {
        document.getElementById("ui_stage").value = stage;
        ui_applying_part = false;
    });
}

function updateCheckboxesFromFlags() {
    // Code
    // after choosing a part from the dropdown, update the checkboxes on the page
    document.getElementById("ui_show_teapot").checked = ui_show_teapot;
    document.getElementById("ui_rotate").checked = ui_rotate;
    document.getElementById("ui_lighting").checked = ui_lighting;
    document.getElementById("ui_texture").checked = ui_texture;
    document.getElementById("ui_pause").checked = ui_pause;
    document.getElementById("ui_visualize").checked = ui_visualize_mask;
    document.getElementById("ui_discard").checked = ui_discard;
    document.getElementById("ui_ember").checked = ui_ember;
    document.getElementById("ui_spawn").checked = ui_spawn;
    document.getElementById("ui_sim").checked = ui_simulate;
    document.getElementById("ui_draw_particles").checked = ui_draw_particles;
}

function updateUIReadout() {
    // Code
    var readout = document.getElementById("uiReadout");
    var timeSlider = document.getElementById("ui_time");
    var timeValue = document.getElementById("ui_time_val");
    var cycle = 20.0;

    if (burn_speed > 0.0) {
        cycle = 1.0 / burn_speed;
    }

    if (ui_time_scrubbing == false) {
        timeSlider.max = cycle.toFixed(2);
        timeSlider.value = (effect_time % cycle).toFixed(2);
    }
    timeValue.textContent = effect_time.toFixed(2);

    var text = "time " + effect_time.toFixed(2) + "   phase " + particle_phase + "\nthis frame : ";
    if (ui_reverse == true) {
        text = text + "reverse appear -> ";
    }
    if (ui_spawn == true) {
        text = text + "spawn -> ";
    }
    if (ui_simulate == true) {
        text = text + "simulate -> ";
    }
    else if (ui_draw_particles == true) {
        text = text + "keep spawned sparks -> ";
    }
    if (ui_show_teapot == true) {
        text = text + "draw teapot -> ";
    }
    if (ui_draw_particles == true) {
        text = text + "draw sparks";
    }
    readout.textContent = text;
}

function markUIAsCustom() {
    // if user clicks a checkbox, dropdown should show Custom
    if (ui_applying_part == true) {
        return;
    }
    document.getElementById("ui_stage").value = "custom";
}

function setupDissolveUI() {
    // Code
    // I am not expert in web. So I read each checkbox / slider by id
    // and save the value in a global variable.

    document.getElementById("ui_show_teapot").onchange = function () {
        ui_show_teapot = document.getElementById("ui_show_teapot").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_rotate").onchange = function () {
        ui_rotate = document.getElementById("ui_rotate").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_lighting").onchange = function () {
        ui_lighting = document.getElementById("ui_lighting").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_texture").onchange = function () {
        ui_texture = document.getElementById("ui_texture").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_pause").onchange = function () {
        ui_pause = document.getElementById("ui_pause").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_visualize").onchange = function () {
        ui_visualize_mask = document.getElementById("ui_visualize").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_discard").onchange = function () {
        ui_discard = document.getElementById("ui_discard").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_ember").onchange = function () {
        ui_ember = document.getElementById("ui_ember").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_spawn").onchange = function () {
        ui_spawn = document.getElementById("ui_spawn").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_sim").onchange = function () {
        ui_simulate = document.getElementById("ui_sim").checked;
        markUIAsCustom();
    };
    document.getElementById("ui_draw_particles").onchange = function () {
        ui_draw_particles = document.getElementById("ui_draw_particles").checked;
        markUIAsCustom();
    };

    document.getElementById("ui_stage").onchange = function () {
        var stage = document.getElementById("ui_stage").value;
        applyShowPart(stage);
    };

    document.getElementById("ui_time").oninput = function () {
        ui_time_scrubbing = true;
        effect_time = parseFloat(document.getElementById("ui_time").value);
        document.getElementById("ui_time_val").textContent = effect_time.toFixed(2);
    };
    document.getElementById("ui_time").onchange = function () {
        ui_time_scrubbing = false;
    };

    document.getElementById("ui_speed").oninput = function () {
        burn_speed = parseFloat(document.getElementById("ui_speed").value);
        document.getElementById("ui_speed_val").textContent = burn_speed.toFixed(3);
    };
    document.getElementById("ui_edge").oninput = function () {
        ember_edge_width = parseFloat(document.getElementById("ui_edge").value);
        document.getElementById("ui_edge_val").textContent = ember_edge_width.toFixed(2);
    };
    document.getElementById("ui_density").oninput = function () {
        particles_per_unit_square = parseFloat(document.getElementById("ui_density").value);
        document.getElementById("ui_density_val").textContent = particles_per_unit_square.toFixed(0);
    };
    document.getElementById("ui_size").oninput = function () {
        particle_size = parseFloat(document.getElementById("ui_size").value);
        document.getElementById("ui_size_val").textContent = particle_size.toFixed(3);
    };

    document.getElementById("ui_reset").onclick = function () {
        resetParticles();
    };
}

async function loadTexture(_imageFileName) {
    const image = new Image();
    image.src = _imageFileName;
    await image.decode();

    const imageBitMap = await createImageBitmap(image);
    const textureDescriptor = {
        size: [imageBitMap.width, imageBitMap.height, 1],
        dimension: "2d",
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    };

    const _texture = device.createTexture(textureDescriptor);
    queue.copyExternalImageToTexture({ source: imageBitMap }, { texture: _texture, mipLevel: 0 }, textureDescriptor.size);
    return _texture;
}

function createBindgroupLayoutForTextureAndSampler(_textureSampleType, _textureViewDimension, _isTextureMultiSampled, _textureBindingIndex, _textureShaderStageVisibility,
    _samplerType, _samplerBindingIndex, _samplerShaderStageVisibility) {
    return device.createBindGroupLayout({
        entries: [
            {
                binding: _textureBindingIndex,
                visibility: _textureShaderStageVisibility,
                texture: {
                    sampleType: _textureSampleType,
                    viewDimension: _textureViewDimension,
                    multiSampled: _isTextureMultiSampled,
                },
            },
            {
                binding: _samplerBindingIndex,
                visibility: _samplerShaderStageVisibility,
                sampler: { type: _samplerType },
            },
        ],
    });
}

function createBindGroupForTextureAndSampler(_textureBindingIndex, _texture, _samplerBindingIndex, _sampler, _bindGroupLayout) {
    return device.createBindGroup({
        layout: _bindGroupLayout,
        entries: [
            { binding: _textureBindingIndex, resource: _texture.createView() },
            { binding: _samplerBindingIndex, resource: _sampler },
        ],
    });
}

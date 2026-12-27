Dissolve Effect
=============================================================================================================================================

This is my WebGPU version of the Android Vulkan dissolve app.

What I am drawing:
	marble teapot with Phong lighting
	burning mask that eats the surface over time
	compute shaders to spawn and move sparks
	sparks sitting on the burn line

How to run:
	> python -m http.server 8000
	browser URL => http://localhost:8000/index.html

The panel on the right can turn each part on or off.
I am not expert in web, so the panel is simple HTML checkboxes and sliders.

Controls:
	F       fullscreen
	Escape  UnInitialize

WebGPU changes I had to make:
	Android buffer device address  -> storage buffers and bind groups
	gl_PointSize                   -> small quads, because WebGPU points are 1 pixel
	push constants                 -> small util uniform
	GLSL includes                  -> helper functions inside canvas.js
	one recorded command buffer    -> record commands every frame

Teapot mesh, Mesh.js, marble.png and Phong lighting came from FBO_R2T.
Burn and particle logic came from the Android shaders.

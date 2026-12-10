// Package realtime runs a small fixed-shape network every frame on WebGPU
// with almost no host work, sharing GPU memory with a renderer.
//
// Per-frame replay: Record runs a forward once, eagerly, while capturing
// every dispatch, device copy and zero fill it sends to the GPU, and keeps
// every buffer that forward allocated. Plan.Run then re-encodes the same
// commands into one command buffer and submits it: no tensor allocation,
// no parameter staging, no bind group creation and one submit per frame.
// Zero fills of buffers that the next command overwrites completely are
// left out. Plan.Write updates an input from the host (one queue write);
// an input already on the GPU needs nothing.
//
//	in, _ := tensor.Zeros(dtype.F32, []int{1, 3, 1080, 1920}, gpu)
//	var out *tensor.Tensor
//	plan, err := realtime.Record(func() (err error) {
//		out, err = net.Forward(in)
//		return err
//	})
//	for each frame {
//		plan.Write(in, frameBytes) // or nothing: in wraps the engine's buffer
//		plan.Run()                 // out now holds this frame's result
//	}
//
// The recorded function must stay on the GPU (no reads back to the host,
// no host branches on data) and have the same shapes every frame; the
// tensors it reads (weights, inputs) must stay alive, which the plan's hold
// on the function's closure ensures for anything it captures.
//
// Engine interop is in interop.go: an engine's buffers and textures as
// tensor storage, the output buffer's handle, and RGBA8 pack / unpack.
//
// Everything here needs the WebGPU backend; with -tags nowebgpu every call
// returns an error.
package realtime

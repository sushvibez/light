package engine

import (
	"image"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/internal/testtmp"
)

// A llava_next repo whose tokenizer_config.json carries a text-only
// Mistral template (as llava-v1.6-mistral-7b-hf's does) renders through the
// processor's chat_template.json, which places the <image> tokens; its
// parts-only content also gets parts for text-only turns.
func TestLlavaProcessorTemplate(t *testing.T) {
	dir := testtmp.Dir(t)
	files := map[string]string{
		"config.json": `{"model_type": "llava_next", "vision_config": {"model_type": "clip_vision_model"}}`,
		"tokenizer_config.json": `{"bos_token": "<s>", "eos_token": "</s>",
 "chat_template": "{{ bos_token }}{% for message in messages %}[INST] {{ message['content'] }} [/INST]{% endfor %}"}`,
		// llava-hf/llava-v1.6-mistral-7b-hf's chat_template.json
		"chat_template.json": `{"chat_template": "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<<SYS>>\n' + message['content'][0]['text'] + '\n<</SYS>>\n\n' }}{% elif message['role'] == 'user' %}{{ '[INST] ' }}{# Render all images first #}{% for content in message['content'] | selectattr('type', 'equalto', 'image') %}{{ '<image>\n' }}{% endfor %}{# Render all text next #}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{{ content['text'] }}{% endfor %}{{' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'][0]['text'] + '</s> '}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"}`,
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	ct := loadChatTemplate(Spec{Repo: dir}, nil)
	if ct == nil {
		t.Fatal("no chat template loaded")
	}
	if !ct.ListContent {
		t.Error("the processor template should get list content")
	}
	tpl := withJinja(templates["mistral"], ct)
	img := image.NewRGBA(image.Rect(0, 0, 4, 4))
	msgs := []Message{
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "Hello."},
		{Role: "user", Content: "What is this?", Images: []image.Image{img}},
	}
	if got, want := tpl.Render(msgs), "[INST] Hi [/INST] Hello.</s> [INST] <image>\nWhat is this? [/INST]"; got != want {
		t.Errorf("render:\n got %q\nwant %q", got, want)
	}
}

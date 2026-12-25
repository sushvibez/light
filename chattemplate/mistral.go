package chattemplate

import _ "embed"

// mistralV15 is the chat template mistral-common 2.0.0rc1 generates for a
// Tekken v15 tokenizer with images, [THINK] and the reasoning_effort model
// setting (low / high / max, default high): convert_tokenizer_to_chat_template
// on Mistral 5 Nano's tekken.json (scripts/verify/ref_tekken_v15.py).
//
//go:embed mistral_v15.jinja
var mistralV15 string

// MistralV15 returns the chat template of a Tekken v15 checkpoint, which
// ships tekken.json and no chat_template (Mistral 5). The reasoning effort
// is the reasoning_effort variable (Options.Vars); the template rejects
// values other than low, high and max.
func MistralV15() (*Template, error) {
	return New(mistralV15, map[string]string{"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>"})
}

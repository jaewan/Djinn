import unittest


class EosContractTests(unittest.TestCase):
    def generate(self,eos):
        import torch
        from transformers import LlamaConfig,LlamaForCausalLM,GenerationConfig
        model=LlamaForCausalLM(LlamaConfig(vocab_size=8,hidden_size=8,
            intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,
            num_key_value_heads=2,max_position_embeddings=32,
            bos_token_id=1,eos_token_id=0,pad_token_id=2)).eval()
        with torch.no_grad():
            for p in model.parameters():p.zero_()
            result=model.generate(input_ids=torch.tensor([[1]]),attention_mask=torch.ones(1,1,dtype=torch.long),
                generation_config=GenerationConfig(max_new_tokens=3,do_sample=False,
                    eos_token_id=eos,pad_token_id=2,return_dict_in_generate=True,output_logits=True))
        return result.sequences[0,1:].tolist()

    def test_none_falls_back_and_stops(self):
        self.assertEqual(self.generate(None),[0])

    def test_empty_list_really_disables_eos(self):
        self.assertEqual(self.generate([]),[0,0,0])


if __name__=='__main__':unittest.main()

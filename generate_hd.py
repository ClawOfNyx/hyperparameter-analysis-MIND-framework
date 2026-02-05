import os

# --------------------------------------------- #
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
model_type = "7b"
model_family = "llamabase"
result_path = f"./auto-labeled/output/{model_family}{model_type}"

BATCH_SAVE_INTERVAL = 5
# --------------------------------------------- #


print("=" * 60)
print("Script started successfully!")
print(f"Model: {model_family}{model_type}")
print(f"Result path: {result_path}")
print(f"Checkpoint interval: every {BATCH_SAVE_INTERVAL} samples")
print("=" * 60) 

print(f"{model_family}{model_type}")

import torch
from utils.model import get_model
from utils.gen import chat_change_with_answer

print("\nLoading model...")
model, tokenizer, generation_config, at_id = get_model(model_type, model_family, 1)

print("Model loaded successfully!")

model.eval()

torch.set_grad_enabled(False)

from tqdm import tqdm
import json

import json
import torch
from tqdm import tqdm


    
def prompt_chat(title):
    return [{"role": "user", "content": f"Question: Tell me something about {title}.\nAnswer: "}]


def get_tokenized_ids(otext, title=None):
    text = otext.replace("@", "").replace("  ", " ").replace("  ", " ")
    text = tokenizer.decode(tokenizer(text.strip(), return_tensors='pt')['input_ids'].tolist()[0]).replace("<s>", "").replace("</s>", "")
    if model_family == "vicuna":
        text = f"A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.\n\nUSER: Question: Tell me something about {title}.\nAnswer: \nASSISTANT: {text}"
    if "chat" in model_family:
        return chat_change_with_answer(prompt_chat(title), text.strip(), tokenizer)
    return tokenizer(text.strip(), return_tensors='pt')['input_ids'].tolist()

def get_hd(text, title=None):
    ids = get_tokenized_ids(text, title)
    hd = model(torch.tensor(ids).to(model.device), output_hidden_states=True).hidden_states
    hds = hd[1][0][-1].clone().detach()
    for i in range(2, len(hd)):
        hds += hd[i][0][-1].clone().detach()
    hds = hds / (len(hd) - 1)
    
    # only for llamachat

    if model_family == "llamachat":
        start_at = -1
        for i in range(len(ids[0])):
            if ids[0][i:i+4] == [518, 29914, 25580, 29962]:
                start_at = i
                break
        if start_at == -1:
                print("not found")
                start_at = 1
        else:
            start_at += 4
    elif model_family == "vicuna":
        ids2 = tokenizer(f"A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.\n\nUSER: Question: Tell me something about {title}.\nAnswer: \nASSISTANT: ")['input_ids']
        start_at = -1
        ids1 = ids[0]
        for i in range(len(ids1)):
            if i >= len(ids2) or ids1[i] != ids2[i]:
                start_at = i
                break
        assert start_at != -1
    else:
        start_at = 2
    
    hds_mean_1 = torch.mean(hd[1][0][start_at-1:], dim=0)
    assert hds_mean_1.shape[0] == hd[1][0][-1].shape[-1]
    hds_mean_2 = torch.mean(hd[-1][0][start_at-1:], dim=0)

    return hds.tolist(), hds_mean_1.tolist(), hds_mean_2.tolist()

print("\n" + "=" * 60)
print("Starting data processing loop...")
print("=" * 60)

for data_type in ["train", "valid", "test"]:
    
    print(f"\n{'=' * 60}")
    print(f"Processing {data_type.upper()} split")
    print(f"{'=' * 60}")

    try:
        data = json.load(open(f"{result_path}/data_{data_type}.json", encoding='utf-8'))
    except FileNotFoundError:
        print(f"ERROR: File not found: {result_path}/data_{data_type}.json")
        print(f"Skipping {data_type} split...")
        continue
    except Exception as e:
        print(f"ERROR loading data_{data_type}.json: {e}")
        print(f"Skipping {data_type} split...")
        continue

    results_last = []
    results_mean1 = []
    results_mean2 = []
    
    print(f"Output files:")
    print(f"  - {result_path}/last_token_mean_{data_type}.json")
    print(f"  - {result_path}/last_mean_{data_type}.json")
    print("Starting processing...\n")

    for idx, k in enumerate(tqdm(data, desc=f"{data_type}")):
        try:

            hd_last = []
            hd_mean1 = []
            hd_mean2 = []
        
            hdl_origin, hdm1_origin, hdm2_origin = get_hd(k["original_text"], k["title"])
            
            for t_idx, t in enumerate(k["texts"]):
                hdl, hdm1, hdm2 = get_hd(t, k["title"])
                hd_last.append(hdl)
                hd_mean1.append(hdm1)
                hd_mean2.append(hdm2)

            results_last.append({
                "right": hdl_origin,
                "hallu": hd_last,
            })
            results_mean1.append({
                "right": hdm1_origin,
                "hallu": hd_mean1,
            })
            results_mean2.append({
                "right": hdm2_origin,
                "hallu": hd_mean2,
            })
            
            if (idx + 1) % BATCH_SAVE_INTERVAL == 0:
                try:
                    with open(f"{result_path}/last_token_mean_{data_type}.json", "w", encoding='utf-8') as f:
                        json.dump(results_last, f, indent=2)
                    with open(f"{result_path}/last_mean_{data_type}.json", "w", encoding='utf-8') as f:
                        json.dump(results_mean2, f, indent=2)
                    print(f"\n[CHECKPOINT] Saved {len(results_last)} samples to checkpoint files")
                except Exception as e:
                    print(f"\n[ERROR] Failed to save checkpoint: {e}")

        except KeyboardInterrupt:
            print(f"\n[INFO] Interrupted by user at sample {idx}")
            print(f"Saving {len(results_last)} results collected so far...")
            break
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"\n[ERROR] GPU Out of Memory at sample {idx}")
                torch.cuda.empty_cache()
                continue
            else:
                print(f"\n[ERROR] RuntimeError at sample {idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
        except Exception as e:
            print(f"\n[ERROR] Exception at sample {idx}: {type(e).__name__}: {e}")
            print(f"Title: {k.get('title', 'N/A')}")
            import traceback
            traceback.print_exc()
            continue

    # with open(f"{result_path}/last_token_mean_{data_type}.json", "w+") as f:
    #     json.dump(results_last, f)
    # with open(f"{result_path}/last_mean_{data_type}.json", "w+") as f:
    #     json.dump(results_mean2, f)
    # Final save
    print(f"\n{'=' * 60}")
    print(f"Completed processing {data_type} split!")
    print(f"Total samples in file: {len(data)}")
    print(f"Saving final results...")
    
    try:
        with open(f"{result_path}/last_token_mean_{data_type}.json", "w", encoding='utf-8') as f:
            json.dump(results_last, f, indent=2)
        print(f"Successfully saved {len(results_last)} results to last_token_mean_{data_type}.json")
    except Exception as e:
        print(f"ERROR saving last_token_mean_{data_type}.json: {e}")
    
    try:
        with open(f"{result_path}/last_mean_{data_type}.json", "w", encoding='utf-8') as f:
            json.dump(results_mean2, f, indent=2)
        print(f"Successfully saved {len(results_mean2)} results to last_mean_{data_type}.json")
    except Exception as e:
        print(f"ERROR saving last_mean_{data_type}.json: {e}")
    
    print(f"{'=' * 60}\n")

print("\n" + "=" * 60)
print("ALL SPLITS COMPLETED!")
print("=" * 60)


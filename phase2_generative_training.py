###############################################################
# COPY EACH SECTION BELOW AS A SEPARATE CELL IN YOUR
# TRAINING COLAB NOTEBOOK (train_pipeline.ipynb)
#
# ADD THESE AFTER YOUR EXISTING TRAINING (after epoch 20 finishes)
###############################################################


# ============================================================
# CELL A: Load Phi-2 — copy this as one cell
# ============================================================

from transformers import AutoTokenizer, AutoModelForCausalLM

phi2_name = "microsoft/phi-2"

phi2_tokenizer = AutoTokenizer.from_pretrained(phi2_name, trust_remote_code=True)
phi2_tokenizer.pad_token = phi2_tokenizer.eos_token

phi2 = AutoModelForCausalLM.from_pretrained(
    phi2_name,
    torch_dtype=torch.float16,
    trust_remote_code=True
).to(device)

phi2.eval()
for p in phi2.parameters():
    p.requires_grad = False

print("Phi-2 loaded ✅")


# ============================================================
# CELL B: Load Phase 1 checkpoint + Phase 2 training
# ============================================================

# ── Step 0: Load Phase 1 trained weights ──────────────────────
# This is REQUIRED — without this, vqaguider has random weights
# and the projector will learn to project garbage.
PHASE1_PATH = "/content/drive/MyDrive/dataset/vqa_model_best.pt"

print("Loading Phase 1 checkpoint...")
ckpt = torch.load(PHASE1_PATH, map_location=device)
vqaguider.load_state_dict(ckpt["vqaguider"])
projector.load_state_dict(ckpt["projector"])
scorer.load_state_dict(ckpt["scorer"])
print(f"  ✅ Loaded from {PHASE1_PATH} (epoch {ckpt.get('epoch', '?')}, "
      f"acc={ckpt.get('best_acc', '?')})")

# ── Step 1: Freeze VQAGuiderCore (keep Phase 1 weights intact) ──
vqaguider.eval()
for p in vqaguider.parameters():
    p.requires_grad = False

# Also freeze scorer — it's already trained from Phase 1
scorer.eval()
for p in scorer.parameters():
    p.requires_grad = False

# Only train the projector
projector.train()
proj_optimizer = torch.optim.Adam(projector.parameters(), lr=5e-5)

PHASE2_EPOCHS = 30
SAVE_PATH_GEN = "/content/drive/MyDrive/dataset/vqa_model_generative.pt"

print("=" * 60)
print("  Phase 2: Teaching projector to work with Phi-2")
print("=" * 60)

for epoch in range(PHASE2_EPOCHS):
    epoch_loss = 0.0
    count = 0

    for i in range(len(dataset)):
        video_path, question, options, answer_idx = dataset[i]
        answer_text = str(options[answer_idx])

        # Get pre-cached video feature
        vf = video_features[video_path].clone().detach().unsqueeze(0).to(device)
        # Get question embedding
        qf = get_question_embedding(question).unsqueeze(0).to(device)

        # Step 1: Get fusion vector (frozen, no gradient)
        with torch.no_grad():
            fusion_vec, _ = vqaguider(vf, qf)

        # Step 2: Project to Phi-2 space (THIS is what we train)
        prefix = projector(fusion_vec).to(dtype=torch.float16).unsqueeze(1)

        # Step 3: Build prompt + answer
        full_text = f"Question: {question}\nAnswer: {answer_text}"
        enc = phi2_tokenizer(full_text, return_tensors="pt", truncation=True, max_length=128).to(device)

        # Step 4: Get Phi-2 token embeddings and prepend our prefix
        with torch.no_grad():
            token_embeds = phi2.get_input_embeddings()(enc.input_ids)
        inputs_embeds = torch.cat([prefix, token_embeds], dim=1)

        # Step 5: Attention mask
        prefix_mask = torch.ones((1, 1), dtype=enc.attention_mask.dtype, device=device)
        attention_mask = torch.cat([prefix_mask, enc.attention_mask], dim=1)

        # Step 6: Labels — only compute loss on answer part
        prompt_only = f"Question: {question}\nAnswer:"
        prompt_enc = phi2_tokenizer(prompt_only, return_tensors="pt").to(device)
        num_prompt_tokens = prompt_enc.input_ids.shape[1]

        labels = enc.input_ids.clone()
        labels[:, :num_prompt_tokens] = -100  # mask prompt tokens
        prefix_label = torch.full((1, 1), -100, dtype=labels.dtype, device=device)
        labels = torch.cat([prefix_label, labels], dim=1)

        # Step 7: Forward through Phi-2 and get loss
        outputs = phi2(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        # Step 8: Update projector weights
        proj_optimizer.zero_grad()
        loss.backward()
        proj_optimizer.step()

        epoch_loss += loss.item()
        count += 1

    avg_loss = epoch_loss / max(count, 1)
    print(f"Epoch {epoch+1:3d}/{PHASE2_EPOCHS} | Loss: {avg_loss:.4f}")

# Save everything
torch.save({
    "vqaguider": vqaguider.state_dict(),
    "projector": projector.state_dict(),
    "scorer": scorer.state_dict(),
}, SAVE_PATH_GEN)

print(f"\nSaved → {SAVE_PATH_GEN}")
print("Phase 2 done! ✅")


# ============================================================
# CELL C: Test it — copy this as one cell
# ============================================================

projector.eval()

test_video = "/content/drive/MyDrive/dataset/Training/0000/3238737531.mp4"
test_question = "How many children are in the video?"

vf = video_encoder.encode(test_video).unsqueeze(0).to(device)
qf = get_question_embedding(test_question).unsqueeze(0).to(device)

with torch.no_grad():
    fusion_vec, _ = vqaguider(vf, qf)
    prefix = projector(fusion_vec).to(dtype=torch.float16).unsqueeze(1)

    prompt = f"Question: {test_question}\nAnswer:"
    enc = phi2_tokenizer(prompt, return_tensors="pt").to(device)
    token_embeds = phi2.get_input_embeddings()(enc.input_ids)
    inputs_embeds = torch.cat([prefix, token_embeds], dim=1)

    prefix_mask = torch.ones((1, 1), dtype=enc.attention_mask.dtype, device=device)
    attention_mask = torch.cat([prefix_mask, enc.attention_mask], dim=1)

    output = phi2.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=30,
        do_sample=False,
        pad_token_id=phi2_tokenizer.eos_token_id,
    )

answer = phi2_tokenizer.decode(output[0], skip_special_tokens=True)
answer = answer.split("Answer:")[-1].strip()
print(f"Q: {test_question}")
print(f"A: {answer}")

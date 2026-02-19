import torch


def calc_loss_batch(input_batch, target_batch, model, device, ignore_index=-100):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)  # [batch, seq_len, vocab_size]
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_batch.reshape(-1),
        ignore_index=ignore_index,
    )
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None, ignore_index=-100):
    total_loss = 0.0
    n = 0
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        loss = calc_loss_batch(
            input_batch, target_batch, model, device, ignore_index=ignore_index
        )
        total_loss += loss.item()
        n += 1
    return total_loss / n if n else float("nan")


def evaluate_model(model, train_loader, val_loader, device, eval_iter, ignore_index=-100):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
            train_loader, model, device, num_batches=eval_iter, ignore_index=ignore_index
        )
        val_loss = calc_loss_loader(
            val_loader, model, device, num_batches=eval_iter, ignore_index=ignore_index
        )
    model.train()
    return train_loss, val_loss


def train_model_simple(model, train_loader, val_loader,
        optimizer, device, num_epochs,
        eval_freq, eval_iter, start_context, tokenizer, ignore_index=-100):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(
                input_batch, target_batch, model, device, ignore_index=ignore_index
            )
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter, ignore_index=ignore_index
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )
    return train_losses, val_losses, track_tokens_seen


def generate_and_print_sample(model, tokenizer, device, start_context):
    from core.tokenizer import text_to_token_ids, token_ids_to_text
    from core.generate import generate_text_simple

    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    model.train()

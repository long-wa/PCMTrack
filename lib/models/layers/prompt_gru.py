from torch import nn


class PromptGRU(nn.Module):
    """Encode prompt tokens along the token axis and model their temporal order."""

    def __init__(self, num_steps, tokens_per_step, embed_dim):
        super().__init__()
        self.num_steps = num_steps
        self.tokens_per_step = tokens_per_step
        self.embed_dim = embed_dim
        num_tokens = num_steps * tokens_per_step
        num_layers = 4

        self.global_encoder = nn.Linear(num_tokens, num_layers)
        self.local_encoder = nn.Linear(tokens_per_step, 1)
        self.gru = nn.GRU(embed_dim, embed_dim, num_layers=num_layers, batch_first=True)
        self.local_decoder = nn.Linear(num_layers, num_tokens)

    def forward(self, global_prompt, local_prompt):
        batch = global_prompt.size(0)
        expected = (batch, self.num_steps * self.tokens_per_step, self.embed_dim)
        if global_prompt.shape != expected or local_prompt.shape != expected:
            raise ValueError(f"Expected both prompts to have shape {expected}, "
                             f"got {global_prompt.shape} and {local_prompt.shape}")

        # One initial state per GRU layer: [B, C, 8n] -> [4, B, C].
        initial = self.global_encoder(global_prompt.transpose(1, 2))
        initial = initial.permute(2, 0, 1).contiguous()

        # Share the same 8-to-1 projection across all time steps and channels.
        local = local_prompt.reshape(batch, self.num_steps, self.tokens_per_step, self.embed_dim)
        encoded = self.local_encoder(local.transpose(2, 3)).squeeze(-1)
        temporal, states = self.gru(encoded, initial)

        # Recover the full token sequence from the final states of all four layers.
        refined = self.local_decoder(states.permute(1, 2, 0)).transpose(1, 2)
        return temporal, refined


if __name__ == '__main__':
    import torch

    torch.manual_seed(42)
    batch_size, num_steps, tokens_per_step, embed_dim = 2, 5, 8, 768
    num_tokens = num_steps * tokens_per_step
    model = PromptGRU(num_steps, tokens_per_step, embed_dim)
    prediction_head = nn.Linear(embed_dim, 4 * embed_dim)

    global_prompt = torch.randn(batch_size, num_tokens, embed_dim)
    local_prompt = torch.randn_like(global_prompt)
    target = torch.randn(batch_size, 4, embed_dim)
    print('全局提示', list(global_prompt.shape))
    print('局部提示', list(local_prompt.shape))

    # 直接查看 GRU 收到的编码结果和初始状态，避免重复执行编码。
    def show_gru_inputs(module, inputs):
        encoded, initial = inputs
        print('编码后的局部提示', list(encoded.shape))
        print('初始隐藏状态', list(initial.shape))
        assert encoded.shape == (batch_size, num_steps, embed_dim)
        assert initial.shape == (4, batch_size, embed_dim)

    model.gru.register_forward_pre_hook(show_gru_inputs)
    temporal, refined = model(global_prompt, local_prompt)
    print('时序输出', list(temporal.shape))
    print('细化后的局部提示', list(refined.shape))
    assert temporal.shape == (batch_size, num_steps, embed_dim)
    assert refined.shape == global_prompt.shape

    # 与 PCMTrack 的融合和位置监督流程一致。
    theta = 0.4
    fused = (1 - theta) * global_prompt + theta * refined
    position = prediction_head(temporal[:, -1]).reshape(batch_size, 4, embed_dim)
    print('融合后的提示', list(fused.shape))
    print('预测位置嵌入', list(position.shape))
    print('目标位置嵌入', list(target.shape))
    assert position.shape == target.shape
    loss = nn.functional.mse_loss(position, target)
    print('位置预测 MSE', loss.item())

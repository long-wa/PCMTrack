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




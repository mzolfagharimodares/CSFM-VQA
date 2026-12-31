# -*- coding: utf-8 -*-
"""CSFM_VQA.ipynb
"""

# ==============================================================================
# CRC-CSFM Fusion Architecture
# ==============================================================================


class CSFM(nn.Module):

    def __init__(
        self,
        d_v=768,
        d_q=CONFIG["emb_dim"],
        d_f=CONFIG["emb_dim"]
    ):

        super().__init__()


        # Visual Projection

        self.W_v = nn.Linear(
            d_v,
            d_f
        )


        # Question Guided Channel Attention

        self.channel_attention = nn.Sequential(

            nn.Linear(
                d_f + d_q,
                d_f // 2
            ),

            nn.ReLU(),

            nn.Linear(
                d_f // 2,
                d_f
            ),

            nn.Sigmoid()

        )


        # Question Guided Spatial Attention

        self.cross_attention = nn.MultiheadAttention(

            embed_dim=d_f,

            num_heads=8,

            batch_first=True

        )


        self.spatial_projection = nn.Linear(
            d_f,
            1
        )


        # Residual Fusion Gate

        self.fusion_gate = nn.Sequential(

            nn.Linear(
                d_f * 2 + d_q,
                d_f
            ),

            nn.ReLU(),

            nn.Linear(
                d_f,
                d_f
            ),

            nn.Sigmoid()

        )


        self._initialize_weights()



    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:

                    nn.init.zeros_(
                        module.bias
                    )



    def forward(
        self,
        V,
        Q_g,
        Q_t
    ):


        # Visual projection

        V = self.W_v(V)



        # Channel Attention

        V_global = torch.mean(
            V,
            dim=1
        )


        channel_input = torch.cat(
            [
                V_global,
                Q_g
            ],
            dim=-1
        )


        alpha = self.channel_attention(
            channel_input
        ).unsqueeze(1)


        V_c = V * alpha



        # Spatial Attention

        attn_out, _ = self.cross_attention(

            query=V_c,

            key=Q_t,

            value=Q_t

        )


        beta = torch.sigmoid(
            self.spatial_projection(attn_out)
        )


        V_s = V_c * beta



        # Residual Fusion Gate

        Q_expand = Q_g.unsqueeze(1).expand(
            -1,
            V.size(1),
            -1
        )


        fusion_input = torch.cat(
            [
                V_c,
                V_s,
                Q_expand
            ],
            dim=-1
        )


        gate = self.fusion_gate(
            fusion_input
        )


        F_fusion = (
            gate * V_s
            +
            V
        )


        return F_fusion




# ==============================================================================
# CRC-CSFM Wrapper
# ==============================================================================


class CRC_CSFM(nn.Module):

    def __init__(self):

        super().__init__()

        self.csfm = CSFM(
            d_v=768,
            d_q=CONFIG["emb_dim"],
            d_f=CONFIG["emb_dim"]
        )


    def forward(
        self,
        v_feat,
        q_g,
        q_t
    ):

        return self.csfm(
            v_feat,
            q_g,
            q_t
        )



# ==============================================================================
# Instantiate Model
# ==============================================================================


crc_csfm = CRC_CSFM().to(DEVICE)

crc_csfm.eval()



trainable_params = sum(
    p.numel()
    for p in crc_csfm.parameters()
    if p.requires_grad
)



print("=" * 60)

print("CRC-CSFM loaded successfully")

print("Device:", DEVICE)


if DEVICE.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


print(
    f"Trainable parameters: {trainable_params:,}"
)

print("=" * 60)

# ==============================================================================
# CRC-CSFM + FLAN-T5-small Decoder Integration
# Google Colab GPU Version
# ==============================================================================


from transformers import (
    AutoTokenizer,
    T5ForConditionalGeneration
)



class CRC_CSFM_FLAN_VQA(nn.Module):

    def __init__(self):

        super().__init__()


        # --------------------------------------------------
        # CRC-CSFM Fusion Module
        # --------------------------------------------------

        self.csfm = CRC_CSFM()



        # --------------------------------------------------
        # FLAN-T5-small Decoder
        # --------------------------------------------------

        self.decoder = T5ForConditionalGeneration.from_pretrained(
            CONFIG["decoder_model_name"]
        )


        # Freeze FLAN-T5

        for param in self.decoder.parameters():

            param.requires_grad = False


        self.decoder.eval()


        # Reduce memory usage

        self.decoder.config.use_cache = False



        # --------------------------------------------------
        # Projection:
        # CSFM dimension -> T5 hidden dimension
        # --------------------------------------------------

        t5_dim = self.decoder.config.d_model


        self.multimodal_projection = nn.Linear(

            CONFIG["emb_dim"],

            t5_dim

        )



    def forward(

        self,

        v_feat,

        q_g,

        q_t,

        labels=None

    ):


        fusion_features = self.csfm(

            v_feat,

            q_g,

            q_t

        )


        encoder_embeds = self.multimodal_projection(

            fusion_features

        )


        attention_mask = torch.ones(

            encoder_embeds.size()[:-1],

            dtype=torch.long,

            device=encoder_embeds.device

        )


        outputs = self.decoder(

            inputs_embeds=encoder_embeds,

            attention_mask=attention_mask,

            labels=labels

        )


        return outputs




# ==============================================================================
# Answer Tokenizer
# ==============================================================================


answer_tokenizer = AutoTokenizer.from_pretrained(

    CONFIG["decoder_model_name"]

)



# ==============================================================================
# Create Model
# ==============================================================================


vqa_model = CRC_CSFM_FLAN_VQA().to(DEVICE)



vqa_model.eval()



# ==============================================================================
# Trainable Parameters
# ==============================================================================


trainable_params = sum(

    p.numel()

    for p in vqa_model.parameters()

    if p.requires_grad

)


total_params = sum(

    p.numel()

    for p in vqa_model.parameters()

)



print("=" * 70)

print("CRC-CSFM + FLAN-T5-small loaded successfully")

print("Model Device:", DEVICE)

print("Decoder Device:", next(vqa_model.decoder.parameters()).device)


print(
    f"Trainable parameters: {trainable_params:,}"
)


print(
    f"Total parameters: {total_params:,}"
)

print("=" * 70)




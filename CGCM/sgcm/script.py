import json
import os
import torch
from PIL import Image
from einops import rearrange
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.utils import make_grid
from einops.layers.torch import Rearrange
from dataclasses import asdict, dataclass
from lightning.pytorch import LightningDataModule
from torchvision.transforms import functional as TF
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import LearningRateMonitor
from typing import Any, Callable, List, Optional, Tuple, Union
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning import LightningDataModule, LightningModule, Trainer, seed_everything

from sgcm.utils import (
    ConsistencySamplingAndEditing,
    ImprovedConsistencyTraining,
    pseudo_huber_loss,
    update_ema_model_,
)

torch.set_float32_matmul_precision('high')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

class PairedDatasetConditional(Dataset):
    def __init__(
        self,
        visible_dir: str,
        infrared_dir: str,
        mask_dir: str,
        depthmap_dir: str,
        sota_output_dir: str,
        transform: Optional[Callable] = None,
        resize_size: Tuple[int, int] = (256, 256)
    ):
        self.visible_dir = visible_dir
        self.infrared_dir = infrared_dir
        self.mask_dir = mask_dir
        self.sota_output_dir = sota_output_dir
        self.visible_images = sorted(os.listdir(visible_dir))
        self.infrared_images = sorted(os.listdir(infrared_dir))
        self.transform = transform
        self.resize_size = resize_size
        self.depthmap_dir = depthmap_dir
    

    def _find_image(self, base_dir, filename):
        name, _ = os.path.splitext(filename)
        for ext in (".jpg", ".png"):
            path = os.path.join(base_dir, name + ext)
            if os.path.exists(path):
                return path
        raise FileNotFoundError(f"File not found for {filename} in {base_dir}")

   
    def __len__(self) -> int:
        return len(self.visible_images)

    def __getitem__(self, index: int) -> Optional[Tuple[Tensor, Tensor]]:

        visible_path = self._find_image(self.visible_dir, self.visible_images[index])
        infrared_path = self._find_image(self.infrared_dir, self.visible_images[index])
        depthmap_path = self._find_image(self.depthmap_dir, self.visible_images[index])
        mask_path = self._find_image(self.mask_dir, self.visible_images[index])
        sota_output_path = self._find_image(self.sota_output_dir, self.visible_images[index])

        visible_image = Image.open(visible_path).convert("RGB")
        infrared_image = Image.open(infrared_path).convert("L")
        mask = Image.open(mask_path).convert("L")
        depth_map = Image.open(depthmap_path).convert('L')
        sota_output_image = Image.open(sota_output_path).convert('L')
        
        if visible_image.size != infrared_image.size:
            print(f"Skipping image pair at index {index} due to mismatched sizes")
            return None
        
        # Perform synchronized random horizontal flip
        if torch.rand(1).item() > 0.5:
            visible_image = TF.hflip(visible_image)
            infrared_image = TF.hflip(infrared_image)
            mask = TF.hflip(mask)
            depth_map = TF.hflip(depth_map)
            sota_output_image = TF.hflip(sota_output_image)
    
        # Resizing by taking maximum possible square crop
        crop = min(visible_image.size[0], visible_image.size[1])
        w, h = visible_image.size[0], visible_image.size[1]
        visible_image = visible_image.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
        infrared_image = infrared_image.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
        mask = mask.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
        depth_map = depth_map.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
       
        # resize to 256x256
        visible_image = TF.resize(visible_image, self.resize_size)
        infrared_image = TF.resize(infrared_image, self.resize_size)
        mask = TF.resize(mask, self.resize_size)
        depth_map = TF.resize(depth_map, self.resize_size)

        if self.transform:
            visible_image = self.transform(visible_image)
            infrared_image = self.transform(infrared_image)
            depth_map = self.transform(depth_map)
            mask = self.transform(mask)
            sota_output_image = self.transform(sota_output_image)

        return torch.cat([visible_image, mask, depth_map, sota_output_image], dim=0), infrared_image

def GroupNorm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=min(32, channels // 4), num_channels=channels)

class SelfAttention(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_heads: int = 8,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.dropout = dropout

        self.qkv_projection = nn.Sequential(
            GroupNorm(in_channels),
            nn.Conv2d(in_channels, 3 * in_channels, kernel_size=1, bias=False),
            Rearrange("b (i h d) x y -> i b h (x y) d", i=3, h=n_heads),
        )
        self.output_projection = nn.Sequential(
            Rearrange("b h l d -> b l (h d)"),
            nn.Linear(in_channels, out_channels, bias=False),
            Rearrange("b l d -> b d l"),
            GroupNorm(out_channels),
            nn.Dropout1d(dropout),
        )
        self.residual_projection = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.qkv_projection(x).unbind(dim=0)

        output = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        output = self.output_projection(output)
        output = rearrange(output, "b c (x y) -> b c x y", x=x.shape[-2], y=x.shape[-1])

        return output + self.residual_projection(x)

class UNetBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        noise_level_channels: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.input_projection = nn.Sequential(
            GroupNorm(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding="same"),
            nn.Dropout2d(dropout),
        )
        self.noise_level_projection = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(noise_level_channels, out_channels, kernel_size=1),
        )
        self.output_projection = nn.Sequential(
            GroupNorm(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding="same"),
            nn.Dropout2d(dropout),
        )
        self.residual_projection = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor, noise_level: Tensor) -> Tensor:
        h = self.input_projection(x)
        h = h + self.noise_level_projection(noise_level)

        return self.output_projection(h) + self.residual_projection(x)

class UNetBlockWithSelfAttention(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        noise_level_channels: int,
        n_heads: int = 8,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.unet_block = UNetBlock(
            in_channels, out_channels, noise_level_channels, dropout
        )
        self.self_attention = SelfAttention(
            out_channels, out_channels, n_heads, dropout
        )

    def forward(self, x: Tensor, noise_level: Tensor) -> Tensor:
        return self.self_attention(self.unet_block(x, noise_level))

class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()

        self.projection = nn.Sequential(
            Rearrange("b c (h ph) (w pw) -> b (c ph pw) h w", ph=2, pw=2),
            nn.Conv2d(4 * channels, channels, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.projection(x)

class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()

        self.projection = nn.Sequential(
            nn.Upsample(scale_factor=2.0, mode="nearest"),
            nn.Conv2d(channels, channels, kernel_size=3, padding="same"),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.projection(x)

class NoiseLevelEmbedding(nn.Module):
    def __init__(self, channels: int, scale: float = 0.02) -> None:
        super().__init__()

        self.W = nn.Parameter(torch.randn(channels // 2) * scale, requires_grad=False)

        self.projection = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.SiLU(),
            nn.Linear(4 * channels, channels),
            Rearrange("b c -> b c () ()"),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = x[:, None] * self.W[None, :] * 2 * torch.pi
        h = torch.cat([torch.sin(h), torch.cos(h)], dim=-1)

        return self.projection(h)

@dataclass
class UNetConfig:
    in_channels: int = 7
    ir_out_channels: int = 1
    noise_level_channels: int = 256
    noise_level_scale: float = 0.02
    n_heads: int = 8
    top_blocks_channels: Tuple[int, ...] = (128, 128)
    top_blocks_n_blocks_per_resolution: Tuple[int, ...] = (2, 2)
    top_blocks_has_resampling: Tuple[bool, ...] = (True, True)
    top_blocks_dropout: Tuple[float, ...] = (0.0, 0.0)
    mid_blocks_channels: Tuple[int, ...] = (256, 512)
    mid_blocks_n_blocks_per_resolution: Tuple[int, ...] = (4, 4)
    mid_blocks_has_resampling: Tuple[bool, ...] = (True, False)
    mid_blocks_dropout: Tuple[float, ...] = (0.0, 0.3)

class UNet(nn.Module):
    def __init__(self, config: UNetConfig) -> None:
        super().__init__()

        self.config = config

        self.input_projection = nn.Conv2d(
            config.in_channels,
            config.top_blocks_channels[0],
            kernel_size=3,
            padding="same",
        )
        self.top_encoder_blocks = self._make_encoder_blocks(
            self.config.top_blocks_channels + self.config.mid_blocks_channels[:1],
            self.config.top_blocks_n_blocks_per_resolution,
            self.config.top_blocks_has_resampling,
            self.config.top_blocks_dropout,
            self._make_top_block,
        )
        self.mid_encoder_blocks = self._make_encoder_blocks(
            self.config.mid_blocks_channels + self.config.mid_blocks_channels[-1:],
            self.config.mid_blocks_n_blocks_per_resolution,
            self.config.mid_blocks_has_resampling,
            self.config.mid_blocks_dropout,
            self._make_mid_block,
        )
        self.mid_ir_decoder_blocks = self._make_decoder_blocks(
            self.config.mid_blocks_channels + self.config.mid_blocks_channels[-1:],
            self.config.mid_blocks_n_blocks_per_resolution,
            self.config.mid_blocks_has_resampling,
            self.config.mid_blocks_dropout,
            self._make_mid_block,
        )

        self.top_ir_decoder_blocks = self._make_decoder_blocks(
            self.config.top_blocks_channels + self.config.mid_blocks_channels[:1],
            self.config.top_blocks_n_blocks_per_resolution,
            self.config.top_blocks_has_resampling,
            self.config.top_blocks_dropout,
            self._make_top_block,
        )

        self.ir_output_projection = nn.Conv2d(
            config.top_blocks_channels[0],
            config.ir_out_channels,
            kernel_size=3,
            padding="same",
        )


    def forward(self, x: Tensor, noise_level: Tensor, v: Tensor) -> Tensor:

        x = torch.cat([x, v], dim = 1)
        h = self.input_projection(x)
        
        top_encoder_embeddings = []
        for block in self.top_encoder_blocks:
            if isinstance(block, UNetBlock):
                h = block(h, noise_level)
                top_encoder_embeddings.append(h)
            else:
                h = block(h)

        mid_encoder_embeddings = []
        for block in self.mid_encoder_blocks:
            if isinstance(block, UNetBlockWithSelfAttention):
                h = block(h, noise_level)
                mid_encoder_embeddings.append(h)
            else:
                h = block(h)

        h_ir = h

        for block in self.mid_ir_decoder_blocks:
            if isinstance(block, UNetBlockWithSelfAttention):
                h_ir = torch.cat((h_ir, mid_encoder_embeddings.pop()), dim=1)
                h_ir = block(h_ir, noise_level)
            else:
                h_ir = block(h_ir)
                
        for block in self.top_ir_decoder_blocks:
            if isinstance(block, UNetBlock):
                h_ir = torch.cat((h_ir, top_encoder_embeddings.pop()), dim=1)
                h_ir = block(h_ir, noise_level)
            else:
                h_ir = block(h_ir)
                

        ir_output = self.ir_output_projection(h_ir)

        return ir_output

    def _make_encoder_blocks(
        self,
        channels: Tuple[int, ...],
        n_blocks_per_resolution: Tuple[int, ...],
        has_resampling: Tuple[bool, ...],
        dropout: Tuple[float, ...],
        block_fn: Callable[[], nn.Module],
    ) -> nn.ModuleList:
        blocks = nn.ModuleList()

        channel_pairs = list(zip(channels[:-1], channels[1:]))
        for idx, (in_channels, out_channels) in enumerate(channel_pairs):
            for _ in range(n_blocks_per_resolution[idx]):
                blocks.append(block_fn(in_channels, out_channels, dropout[idx]))
                in_channels = out_channels

            if has_resampling[idx]:
                blocks.append(Downsample(out_channels))

        return blocks

    def _make_decoder_blocks(
        self,
        channels: Tuple[int, ...],
        n_blocks_per_resolution: Tuple[int, ...],
        has_resampling: Tuple[bool, ...],
        dropout: Tuple[float, ...],
        block_fn: Callable[[], nn.Module],
    ) -> nn.ModuleList:
        blocks = nn.ModuleList()

        channel_pairs = list(zip(channels[:-1], channels[1:]))[::-1]
        for idx, (out_channels, in_channels) in enumerate(channel_pairs):
            if has_resampling[::-1][idx]:
                blocks.append(Upsample(in_channels))

            inner_blocks = []
            for _ in range(n_blocks_per_resolution[::-1][idx]):
                inner_blocks.append(
                    block_fn(in_channels * 2, out_channels, dropout[::-1][idx])
                )
                out_channels = in_channels
            blocks.extend(inner_blocks[::-1])

        return blocks

    def _make_top_block(
        self, in_channels: int, out_channels: int, dropout: float
    ) -> UNetBlock:
        return UNetBlock(
            in_channels,
            out_channels,
            self.config.noise_level_channels,
            dropout,
        )

    def _make_mid_block(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
    ) -> UNetBlockWithSelfAttention:
        return UNetBlockWithSelfAttention(
            in_channels,
            out_channels,
            self.config.noise_level_channels,
            self.config.n_heads,
            dropout,
        )

    def save_pretrained(self, pretrained_path: str) -> None:
        os.makedirs(pretrained_path, exist_ok=True)

        with open(os.path.join(pretrained_path, "config.json"), mode="w") as f:
            json.dump(asdict(self.config), f)

        torch.save(self.state_dict(), os.path.join(pretrained_path, "model.pt"))

    @classmethod
    def from_pretrained(cls, pretrained_path: str) -> "UNet":
        with open(os.path.join(pretrained_path, "config.json"), mode="r") as f:
            config_dict = json.load(f)
        config = UNetConfig(**config_dict)

        model = cls(config)
        return model

@dataclass
class ImageDataModuleConfig:
    data_dir: str = "../dataset"  # Path to the dataset directory
    image_size_resize: Tuple[int, int] = (256, 256) # Resize to 128x128
    batch_size: int = 4 # Number of images in each batch
    num_workers: int = 8  # Number of worker threads for data loading
    pin_memory: bool = True  # Whether to pin memory in data loader
    persistent_workers: bool = True  # Keep workers alive between epochs

class SGCMDataModule(LightningDataModule):
    def __init__(self, config: ImageDataModuleConfig) -> None:
        super().__init__()
        self.config = config

    def setup(self, stage: str = None) -> None:
        # Define transforms excluding cropping and resizing
        self.transform = T.Compose([
            T.ToTensor(), # converted to pytorch tensor --> pixel values normalized to [0,1] --> Shape (C, H, W)
            T.Lambda(lambda x: (x * 2) - 1),  # Normalize to [-1, 1]
        ])

        self.dataset = PairedDatasetConditional(
            visible_dir=f"{self.config.data_dir}/train/rgb",
            infrared_dir=f"{self.config.data_dir}/train/ir",
            mask_dir=f"{self.config.data_dir}/train/segmentation_masks",
            depthmap_dir=f"{self.config.data_dir}/train/depth_maps",
            sota_output_dir=f"{self.config.data_dir}/train/sota_outputs",
            transform=self.transform,
            resize_size=self.config.image_size_resize
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            persistent_workers=self.config.persistent_workers,
        )
      
class SGCMModel(nn.Module):
    def __init__(self, unet_config: UNetConfig) -> None:
        super().__init__()

        self.unet = UNet(unet_config)

        self.noise_level_embedding = NoiseLevelEmbedding(
            unet_config.noise_level_channels, unet_config.noise_level_scale
        )
        
    def forward(self, x: Tensor, noise_level: Tensor, v: Tensor) -> Tensor:
        noise_level = self.noise_level_embedding(noise_level)
        ir_output = self.unet(x, noise_level, v)
        return ir_output
    

@dataclass
class LitImprovedConsistencyModelConfig:
    ema_decay_rate: float = 0.99993
    lr: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.995)
    lr_scheduler_start_factor: float = 1e-5
    lr_scheduler_iters: int = 10_000
    sample_every_n_steps: int = 10_000
    num_samples: int = 8
    sampling_sigmas: Tuple[Tuple[int, ...], ...] = (
        (80,),
        (80.0, 0.661),
        (80.0, 24.4, 5.84, 0.9, 0.661),
    )

class SGCMImprovedConsistencyModel(LightningModule):
    def __init__(
        self,
        consistency_training: ImprovedConsistencyTraining,
        consistency_sampling: ConsistencySamplingAndEditing,
        model: SGCMModel,
        ema_model: UNet,
        config: LitImprovedConsistencyModelConfig,
    ) -> None:
        super().__init__()

        self.consistency_training = consistency_training
        self.consistency_sampling = consistency_sampling
        self.model = model
        self.ema_model = ema_model   
        self.config = config
        self.automatic_optimization = False

        # Freeze the EMA model and set it to eval mode
        for param in self.ema_model.parameters():
            param.requires_grad = False
        self.ema_model = self.ema_model.eval()

    def training_step(self, batch: Union[Tensor, List[Tensor]], batch_idx: int) -> None:
        
        visible_images, infrared_images = batch  # Unpack the batch
        

        output = self.consistency_training(
            self.model, 
            infrared_images, 
            visible_images,  # Pass visible images to the training function,
            self.global_step, 
            self.trainer.max_steps
        )
        
        ir_loss = (pseudo_huber_loss(output.ir_predicted, output.ir_target) * output.loss_weights).mean()

        loss = ir_loss

        self.log_dict({"train_loss": loss, "ir_loss": ir_loss})

        optA= self.optimizers()
        schedA = self.lr_schedulers()

        optA.zero_grad()
        self.manual_backward(loss)
        optA.step()
        schedA.step()


    def on_train_batch_end(
        self, outputs: Any, batch: Union[Tensor, List[Tensor]], batch_idx: int
    ) -> None:
        update_ema_model_(self.model.unet, self.ema_model, self.config.ema_decay_rate)

        if (
            (self.global_step + 1) % self.config.sample_every_n_steps == 0
        ) or self.global_step == 0:
            self.__sample_and_log_samples(batch)

    def configure_optimizers(self):
        optA = torch.optim.Adam(
            self.model.unet.parameters(), lr=self.config.lr, betas=self.config.betas
        )
        sched = torch.optim.lr_scheduler.LinearLR(
            optA,
            start_factor=self.config.lr_scheduler_start_factor,
            total_iters=self.config.lr_scheduler_iters,
        )
        sched = {"scheduler": sched, "interval": "step", "frequency": 1}
   
        return [optA], [sched]

    @torch.no_grad()
    def __sample_and_log_samples(self, batch: Union[Tensor, List[Tensor]]) -> None:
        if isinstance(batch, list):
            batch = batch[0]

        # Ensure the number of samples does not exceed the batch size
        num_samples = min(self.config.num_samples, batch.shape[0])
        noise = torch.randn_like(batch[:num_samples])

        # Log ground truth samples
        self.__log_images(
            batch[:num_samples].detach().clone(), f"ground_truth", self.global_step
        )

        for sigmas in self.config.sampling_sigmas:
            samples = self.consistency_sampling(
                self.ema_model, noise, sigmas, clip_denoised=True, verbose=True
            )
            samples = samples.clamp(min=-1.0, max=1.0)

            # Generated samples
            self.__log_images(
                samples,
                f"generated_samples-sigmas={sigmas}",
                self.global_step,
            )

    @torch.no_grad()
    def __log_images(self, images: Tensor, title: str, global_step: int) -> None:
        images = images.detach().float()

        grid = make_grid(
            images.clamp(-1.0, 1.0), value_range=(-1.0, 1.0), normalize=True
        )
        self.logger.experiment.add_image(title, grid, global_step)

@dataclass
class TrainingConfig:
    image_dm_config: ImageDataModuleConfig
    unet_config: UNetConfig
    consistency_training: ImprovedConsistencyTraining
    consistency_sampling: ConsistencySamplingAndEditing
    lit_icm_config: LitImprovedConsistencyModelConfig
    trainer: Trainer
    model_ckpt_path: str = "checkpoints"
    seed: int = 42


def run(
    dataset_root: str,
    ckpt_dir: str = "checkpoints",
    logs_dir: str = "logs",
    max_steps: int = 180000,
    save_every_n_steps: int = 15000,
    batch_size: int = 4,
    ckpt_path: Optional[str] = None

):
    # -----------------------------
    # Setup
    # -----------------------------
    os.makedirs(ckpt_dir, exist_ok=True)

    # Logger
    logger = TensorBoardLogger(logs_dir, name="sgcm")
    # Checkpoint callback
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="{epoch}-{step}",
        save_top_k=-1,
        save_last=True,
        every_n_train_steps=save_every_n_steps,
    )

    # -----------------------------
    # Configs
    # -----------------------------
    training_config = TrainingConfig(
        image_dm_config=ImageDataModuleConfig(data_dir=dataset_root,batch_size=batch_size),

        # RGB(3) + Mask(1) + Depthmap(1) + SOTA_output(1) = 6 input channels + IR(1) = 7 total channels
        unet_config=UNetConfig(in_channels=7, ir_out_channels=1),
        consistency_training=ImprovedConsistencyTraining(final_timesteps=11),
        consistency_sampling=ConsistencySamplingAndEditing(),
        lit_icm_config=LitImprovedConsistencyModelConfig(
            sample_every_n_steps=2100000,
            lr_scheduler_iters=1000,
        ),
        trainer=Trainer(
            max_steps=max_steps,
            precision=32,
            logger=logger,
            callbacks=[
                LearningRateMonitor(logging_interval="step"),
                checkpoint_callback,
            ],
            devices=1,
            accelerator="gpu",
        ),
    )
    seed_everything(training_config.seed)
    # -----------------------------
    # Data + Model
    # -----------------------------
    dm = SGCMDataModule(training_config.image_dm_config)
    dm.setup()

    print("DataModule setup complete.")

    model = SGCMModel(training_config.unet_config).to(torch.device("cpu"))
    ema_model = UNet(training_config.unet_config).to(torch.device("cpu"))

    lit_model = SGCMImprovedConsistencyModel(
        training_config.consistency_training,
        training_config.consistency_sampling,
        model,
        ema_model,
        training_config.lit_icm_config,
    )

    # -----------------------------
    # Training
    # -----------------------------
    print("Starting training...")
    training_config.trainer.fit(
        lit_model,
        datamodule=dm,
        ckpt_path=ckpt_path,  # ← resume support
    )

    print("Training completed.")

    # -----------------------------
    # Saving final model as well
    # -----------------------------
    final_ckpt = os.path.join(ckpt_dir, "final_model.ckpt")
    torch.save(lit_model.model.state_dict(), final_ckpt)
    print(f"Final model saved to: {final_ckpt}")

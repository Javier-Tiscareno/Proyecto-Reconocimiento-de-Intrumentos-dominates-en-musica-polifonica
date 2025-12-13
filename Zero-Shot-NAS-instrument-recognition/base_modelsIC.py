"""
Base Models for Instrument Classification (IRMAS)

Este módulo contiene las arquitecturas de modelos adaptadas para reconocimiento
de instrumentos musicales predominantes usando espectrogramas Mel del dataset IRMAS.

Todas las arquitecturas están adaptadas para:
- Entrada: Espectrogramas Mel con forma (batch, 1, 128, 43)
  - 1 canal (mono)
  - 128 bandas de frecuencia Mel
  - 43 frames temporales
- Salida: 11 clases de instrumentos musicales

Arquitecturas incluidas:
1. Han16 - Arquitectura base del proyecto
2. Han16HalfClass - Variante con capa fully-connected reducida
3. ResNet18 - ResNet adaptado para espectrogramas (implementación manual sin torchvision)
4. ResNet10 - ResNet más simple con menos bloques residuales (variante de ResNet18)
5. CNN-small - Red convolucional pequeña con 3 capas conv
6. ViT-tiny - Vision Transformer adaptado para espectrogramas

NOTA: EfficientNet-B0 y MobileNetV3-small están comentados porque requieren torchvision,
y torchvision requiere Pillow. Los nodos SLURM del servidor no tienen acceso a Pillow.
"""

import torch
import torch.nn as nn
from typing import Optional

# NOTA: torchvision.models NO se importa porque requiere Pillow,
# y los nodos SLURM del servidor no tienen acceso a Pillow.
# ResNet18 se implementa manualmente sin torchvision.
# EfficientNet y MobileNetV3 están comentados por la misma razón.


class Han16(nn.Module):
    """
    Arquitectura Han16 original del proyecto base.
    
    Arquitectura CNN con 4 bloques convolucionales seguidos de capas fully-connected.
    Usa LeakyReLU(0.33) como activación y AdaptiveMaxPool2d para pooling final.
    """
    def __init__(self, num_classes: int = 11):
        super(Han16, self).__init__()
        
        self.stack = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.MaxPool2d(3, stride=3),
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.Conv2d(64, 64, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.MaxPool2d(3, stride=3),
            nn.Dropout(0.25),
            nn.Conv2d(64, 128, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.Conv2d(128, 128, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.MaxPool2d(3, stride=3),
            nn.Dropout(0.25),
            nn.Conv2d(128, 256, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.Conv2d(256, 256, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 1024),
            nn.LeakyReLU(0.33),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x):
        return self.stack(x)


class Han16HalfClass(nn.Module):
    """
    Variante de Han16 con capa fully-connected reducida.
    
    Similar a Han16 pero con una capa fully-connected más pequeña (256 en lugar de 1024).
    """
    def __init__(self, num_classes: int = 11):
        super(Han16HalfClass, self).__init__()
        
        self.stack = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.MaxPool2d(3, stride=3),
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.Conv2d(64, 64, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.MaxPool2d(3, stride=3),
            nn.Dropout(0.25),
            nn.Conv2d(64, 128, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.Conv2d(128, 128, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.MaxPool2d(3, stride=3),
            nn.Dropout(0.25),
            nn.Conv2d(128, 256, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.Conv2d(256, 256, 3, stride=1, padding=2),
            nn.LeakyReLU(0.33),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.33),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.stack(x)


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """Convolución 3x3 con padding."""
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride,
        padding=dilation, groups=groups, bias=False, dilation=dilation
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """Convolución 1x1."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    """Bloque básico de ResNet con 2 capas convolucionales."""
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
    ) -> None:
        super(BasicBlock, self).__init__()
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet18Spectrogram(nn.Module):
    """
    ResNet18 adaptado para espectrogramas de audio.
    
    Implementación manual de ResNet18 (sin torchvision) adaptada para trabajar 
    con entrada de 1 canal y tamaño de espectrograma (128, 43).
    
    NOTA: Esta implementación NO soporta pesos pre-entrenados (pretrained=False siempre).
    El parámetro pretrained se acepta por compatibilidad pero se ignora.
    """
    def __init__(self, num_classes: int = 11, pretrained: bool = False):
        super(ResNet18Spectrogram, self).__init__()
        
        # Nota: pretrained se ignora porque no hay pesos pre-entrenados disponibles
        # sin torchvision. Se mantiene el parámetro por compatibilidad.
        if pretrained:
            print("ADVERTENCIA: pretrained=True se ignora. Esta implementación no soporta pesos pre-entrenados.")
        
        # Primera capa: adaptada para 1 canal (espectrogramas)
        self.inplanes = 64
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Capas residuales
        self.layer1 = self._make_layer(BasicBlock, 64, 2)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)
        
        # Pooling y clasificador
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)
        
        # Inicializar pesos
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _make_layer(
        self,
        block: type,
        planes: int,
        blocks: int,
        stride: int = 1,
        dilate: bool = False,
    ) -> nn.Sequential:
        downsample = None
        previous_dilation = 1
        if dilate:
            previous_dilation = 1
        
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.inplanes, planes, stride, downsample, 1, 64, previous_dilation
            )
        )
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(self.inplanes, planes, groups=1, base_width=64, dilation=previous_dilation)
            )

        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


class ResNet10Spectrogram(nn.Module):
    """
    ResNet10 adaptado para espectrogramas de audio.
    
    Variante más simple de ResNet18 con 1 bloque residual por capa (en lugar de 2).
    Esto reduce aproximadamente a la mitad el número de parámetros, lo que puede ayudar
    a reducir el overfitting en datasets pequeños.
    
    Implementación manual (sin torchvision) adaptada para trabajar 
    con entrada de 1 canal y tamaño de espectrograma (128, 43).
    
    NOTA: Esta implementación NO soporta pesos pre-entrenados (pretrained=False siempre).
    El parámetro pretrained se acepta por compatibilidad pero se ignora.
    """
    def __init__(self, num_classes: int = 11, pretrained: bool = False):
        super(ResNet10Spectrogram, self).__init__()
        
        # Nota: pretrained se ignora porque no hay pesos pre-entrenados disponibles
        # sin torchvision. Se mantiene el parámetro por compatibilidad.
        if pretrained:
            print("ADVERTENCIA: pretrained=True se ignora. Esta implementación no soporta pesos pre-entrenados.")
        
        # Primera capa: adaptada para 1 canal (espectrogramas)
        self.inplanes = 64
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Capas residuales: 1 bloque por capa (en lugar de 2 como en ResNet18)
        self.layer1 = self._make_layer(BasicBlock, 64, 1)
        self.layer2 = self._make_layer(BasicBlock, 128, 1, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 1, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 1, stride=2)
        
        # Pooling y clasificador
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)
        
        # Inicializar pesos
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _make_layer(
        self,
        block: type,
        planes: int,
        blocks: int,
        stride: int = 1,
        dilate: bool = False,
    ) -> nn.Sequential:
        downsample = None
        previous_dilation = 1
        if dilate:
            previous_dilation = 1
        
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.inplanes, planes, stride, downsample, 1, 64, previous_dilation
            )
        )
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(self.inplanes, planes, groups=1, base_width=64, dilation=previous_dilation)
            )

        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


# NOTA: EfficientNet y MobileNetV3 están comentados porque requieren torchvision,
# y torchvision requiere Pillow. Los nodos SLURM del servidor no tienen acceso a Pillow,
# por lo que estos modelos no pueden utilizarse en el entorno de ejecución.
#
# Si en el futuro se resuelve el problema de Pillow en los nodos SLURM,
# se pueden descomentar estas clases y restaurar la importación de torchvision.

# class EfficientNetB0Spectrogram(nn.Module):
#     """
#     EfficientNet-B0 adaptado para espectrogramas de audio.
#     
#     NOTA: Esta clase está comentada porque requiere torchvision,
#     y torchvision requiere Pillow. Los nodos SLURM no tienen acceso a Pillow.
#     """
#     def __init__(self, num_classes: int = 11, pretrained: bool = False):
#         super(EfficientNetB0Spectrogram, self).__init__()
#         raise NotImplementedError(
#             "EfficientNet no está disponible porque requiere torchvision/Pillow. "
#             "Los nodos SLURM del servidor no tienen acceso a Pillow."
#         )


# class MobileNetV3SmallSpectrogram(nn.Module):
#     """
#     MobileNetV3-small adaptado para espectrogramas de audio.
#     
#     NOTA: Esta clase está comentada porque requiere torchvision,
#     y torchvision requiere Pillow. Los nodos SLURM no tienen acceso a Pillow.
#     """
#     def __init__(self, num_classes: int = 11, pretrained: bool = False):
#         super(MobileNetV3SmallSpectrogram, self).__init__()
#         raise NotImplementedError(
#             "MobileNetV3 no está disponible porque requiere torchvision/Pillow. "
#             "Los nodos SLURM del servidor no tienen acceso a Pillow."
#         )


class CNNSmall(nn.Module):
    """
    Red convolucional pequeña con 3 capas convolucionales.
    
    Arquitectura simple y ligera diseñada específicamente para espectrogramas.
    """
    def __init__(self, num_classes: int = 11):
        super(CNNSmall, self).__init__()
        
        self.features = nn.Sequential(
            # Primera capa conv
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            # Segunda capa conv
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            # Tercera capa conv
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class PatchEmbedding(nn.Module):
    """
    Embedding de patches para Vision Transformer.
    
    Divide la imagen en patches y los convierte en embeddings.
    """
    def __init__(self, img_size: tuple = (128, 43), patch_size: tuple = (8, 8), 
                 in_channels: int = 1, embed_dim: int = 192):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
    
    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H', W')
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H'*W', embed_dim)
        return x


class VisionTransformerTiny(nn.Module):
    """
    Vision Transformer (ViT) tiny adaptado para espectrogramas de audio.
    
    Implementación de ViT-tiny adaptada para trabajar con espectrogramas.
    Usa patches de 8x8 para dividir el espectrograma (128, 43).
    """
    def __init__(self, img_size: tuple = (128, 43), patch_size: tuple = (8, 8),
                 in_channels: int = 1, num_classes: int = 11, embed_dim: int = 192,
                 depth: int = 12, num_heads: int = 3, mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        super(VisionTransformerTiny, self).__init__()
        
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.n_patches
        
        # Cls token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)
        
        # Transformer blocks
        dpr = [x.item() for x in torch.linspace(0, dropout, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, dpr[i])
            for i in range(depth)
        ])
        
        # Classifier head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        # Inicialización
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Agregar cls token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches + 1, embed_dim)
        
        # Position embedding
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        
        # Clasificación
        x = self.norm(x)
        cls_token_final = x[:, 0]
        x = self.head(cls_token_final)
        
        return x


class TransformerBlock(nn.Module):
    """
    Bloque Transformer estándar con atención multi-head y MLP.
    """
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, dropout=dropout)
    
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class MultiHeadAttention(nn.Module):
    """
    Atención multi-head estándar.
    """
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0, "dim debe ser divisible por num_heads"
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class Mlp(nn.Module):
    """
    MLP con GELU y dropout.
    """
    def __init__(self, in_features: int, hidden_features: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DropPath(nn.Module):
    """
    Drop path (Stochastic Depth) para regularización.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        random_tensor = keep_prob + torch.rand(x.shape[0], 1, 1, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


def get_model(model_name: str, num_classes: int = 11, pretrained: bool = False):
    """
    Función auxiliar para obtener un modelo por nombre.
    
    Args:
        model_name: Nombre del modelo ('han16', 'han16halfclass', 'resnet18', 'resnet10',
                    'efficientnet_b0', 'mobilenet_v3_small', 'cnn_small', 'vit_tiny')
        num_classes: Número de clases (default: 11 para IRMAS)
        pretrained: Si usar pesos pre-entrenados (solo para algunos modelos)
    
    Returns:
        Modelo instanciado
    """
    model_dict = {
        'han16': Han16,
        'han16halfclass': Han16HalfClass,
        'resnet18': ResNet18Spectrogram,
        'resnet10': ResNet10Spectrogram,
        # 'efficientnet_b0': EfficientNetB0Spectrogram,  # Comentado: requiere torchvision/Pillow
        # 'mobilenet_v3_small': MobileNetV3SmallSpectrogram,  # Comentado: requiere torchvision/Pillow
        'cnn_small': CNNSmall,
        'vit_tiny': VisionTransformerTiny
    }
    
    if model_name.lower() not in model_dict:
        available_models = list(model_dict.keys())
        raise ValueError(
            f"Modelo '{model_name}' no reconocido.\n"
            f"Opciones disponibles: {available_models}\n"
            f"NOTA: efficientnet_b0 y mobilenet_v3_small no están disponibles "
            f"porque requieren torchvision/Pillow, y los nodos SLURM no tienen acceso a Pillow."
        )
    
    model_class = model_dict[model_name.lower()]
    
    # Algunos modelos no aceptan pretrained
    if model_name.lower() in ['han16', 'han16halfclass', 'cnn_small', 'vit_tiny']:
        return model_class(num_classes=num_classes)
    elif model_name.lower() in ['resnet18', 'resnet10']:
        # ResNet18 y ResNet10 aceptan pretrained pero se ignora (no hay pesos pre-entrenados sin torchvision)
        return model_class(num_classes=num_classes, pretrained=pretrained)
    else:
        return model_class(num_classes=num_classes, pretrained=pretrained)


if __name__ == "__main__":
    # Test básico de todas las arquitecturas
    print("Probando todas las arquitecturas...")
    
    # Crear un batch de prueba
    batch_size = 2
    test_input = torch.randn(batch_size, 1, 128, 43)
    
    models_to_test = [
        'han16',
        'han16halfclass',
        'resnet18',
        'resnet10',
        # 'efficientnet_b0',  # Comentado: requiere torchvision/Pillow
        # 'mobilenet_v3_small',  # Comentado: requiere torchvision/Pillow
        'cnn_small',
        'vit_tiny'
    ]
    
    for model_name in models_to_test:
        try:
            print(f"\nProbando {model_name}...")
            model = get_model(model_name, num_classes=11, pretrained=False)
            model.eval()
            
            with torch.no_grad():
                output = model(test_input)
            
            print(f"  Entrada: {test_input.shape}")
            print(f"  Salida: {output.shape}")
            print(f"  Parámetros: {sum(p.numel() for p in model.parameters()):,}")
            print(f"  OK")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    print("\nPruebas completadas.")


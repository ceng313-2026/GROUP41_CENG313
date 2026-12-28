import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import TARGETS
from utils import weighted_r2

# Bağımsız 3 hedef. GDM = Green + Clover, Total = Green + Dead + Clover
BASE_TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]
BASE_IDX = [TARGETS.index(t) for t in BASE_TARGETS]


def derive_from_base(base):
    """(n, 3) [Green, Dead, Clover] -> (n, 5) TARGETS sırasında, GDM ve Total toplamdan."""
    base = np.asarray(base, dtype=float)
    g, d, c = base[:, 0], base[:, 1], base[:, 2]
    out = {"Dry_Green_g": g, "Dry_Dead_g": d, "Dry_Clover_g": c,
           "GDM_g": g + c, "Dry_Total_g": g + d + c}
    return np.column_stack([out[t] for t in TARGETS])


# --------------------------------------------------------------------------
# B0: her hedef için eğitim ortalaması
# --------------------------------------------------------------------------
class MeanBaseline:
    """Görüntüye bakmadan her hedef için eğitim ortalamasını (gram) tahmin eder."""

    def fit(self, X, Y):
        self.mean_ = np.asarray(Y, dtype=float).mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mean_, (len(X), 1))


# --------------------------------------------------------------------------
# B2: renk / örtü özellikleri + Ridge
# --------------------------------------------------------------------------
COLOR_FEATURE_NAMES = [
    "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
    "yesillik", "exg", "ortu", "h_mean", "s_mean", "v_mean", "h_std", "s_std", "v_std",
]


def color_features(path, size=(200, 100)):
    """Tek görüntüden renk ve örtü özellikleri (EDA'daki tanımlarla aynı)."""
    im = Image.open(path).convert("RGB").resize(size)
    rgb = np.asarray(im, dtype=float) / 255
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    toplam = r.mean() + g.mean() + b.mean() + 1e-9
    yesillik = g.mean() / toplam
    exg = (2 * g - r - b).mean()                 # excess green
    ortu = ((g > r) & (g > b)).mean()            # yeşil piksel oranı
    hsv = np.asarray(im.convert("HSV"), dtype=float).reshape(-1, 3) / 255
    return [r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std(),
            yesillik, exg, ortu, *hsv.mean(0), *hsv.std(0)]


def extract_color_features(df, root="data"):
    return pd.DataFrame([color_features(f"{root}/{p}") for p in df["image_path"]],
                        columns=COLOR_FEATURE_NAMES, index=df.index)


class LogRidge:
    """log1p ölçeğinde StandardScaler + Ridge.
    Tahmin expm1 ile grama döner, negatifler 0'a kırpılır.

    derive=True: sadece Green, Dead, Clover öğrenilir; GDM ve Total toplamdan türetilir.
    Bu durumda da fit 5 hedefli Y alır, predict 5 kolon (TARGETS sırasında) döner.
    log=False: log1p dönüşümü yapılmaz, doğrudan gram ölçeğinde öğrenilir.
    """

    def __init__(self, alpha=1.0, derive=False, log=True, pca=None):
        self.alpha = alpha
        self.derive = derive
        self.log = log
        self.pca = pca  # Assignment 2: number of PCA components, None means no PCA

    def fit(self, X, Y):
        Y = np.asarray(Y, dtype=float)
        if self.derive:
            Y = Y[:, BASE_IDX]
        if self.log:
            Y = np.log1p(Y)
        steps = [StandardScaler()]
        if self.pca:
            steps.append(PCA(n_components=self.pca, random_state=42))
        self.model_ = make_pipeline(*steps, Ridge(alpha=self.alpha)).fit(X, Y)
        return self

    def predict(self, X):
        p = self.model_.predict(X)
        if self.log:
            p = np.expm1(p)
        p = np.clip(p, 0, None)
        return derive_from_base(p) if self.derive else p


# --------------------------------------------------------------------------
# B3: pretrained CNN özellikleri + Ridge
# --------------------------------------------------------------------------
def extract_cnn_features(df, root="data", batch_size=16, tile=448, device=None):
    """ImageNet ön-eğitimli ResNet50 ile görüntü başına 2048 boyutlu özellik (fine-tune yok).

    2000x1000 görüntü sol/sağ iki 1000x1000 kareye bölünür (EDA: küçültürken detay kaybolmasın),
    her yarı tile x tile'a küçültülür, iki yarının özellikleri ortalanır.
    torch/torchvision sadece bu fonksiyon çağrılınca import edilir.
    """
    import torch
    import torchvision
    from torchvision import transforms as T

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet50(weights=weights)
    net.fc = torch.nn.Identity()
    net = net.eval().to(device)
    prep = T.Compose([T.Resize((tile, tile)), T.ToTensor(),
                      T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    feats, paths = [], list(df["image_path"])
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            halves = []
            for p in paths[i:i + batch_size]:
                im = Image.open(f"{root}/{p}").convert("RGB")
                w, h = im.size
                halves += [prep(im.crop((0, 0, w // 2, h))), prep(im.crop((w // 2, 0, w, h)))]
            out = net(torch.stack(halves).to(device)).cpu().numpy()
            feats.append(out.reshape(-1, 2, out.shape[-1]).mean(1))
    return pd.DataFrame(np.vstack(feats), index=df.index)


# --------------------------------------------------------------------------
# Çapraz doğrulama
# --------------------------------------------------------------------------
def cross_validate(make_model, X, df, fold_col="fold", targets=TARGETS):
    """Hazır fold kolonuyla CV. (oof_tahmin[n,5], genel_skor, fold_skorları) döner.

    make_model: her fold için yeni model üreten fonksiyon (fit/predict).
    Skor: tüm OOF tahminleri üzerinde global ağırlıklı R² (+ fold bazında).
    """
    X = np.asarray(X, dtype=float)
    Y = df[targets].to_numpy(dtype=float)
    oof = np.zeros_like(Y)
    scores = []
    for k in sorted(df[fold_col].unique()):
        va = (df[fold_col] == k).to_numpy()
        model = make_model().fit(X[~va], Y[~va])
        oof[va] = model.predict(X[va])
        scores.append(weighted_r2(Y[va], oof[va], targets))
    return oof, weighted_r2(Y, oof, targets), scores


def per_target_r2(Y, P, targets=TARGETS):
    """Hedef bazında sıradan R² (teşhis amaçlı, Kaggle skoru değil)."""
    Y, P = np.asarray(Y, float), np.asarray(P, float)
    return {t: 1 - ((Y[:, i] - P[:, i]) ** 2).sum() / ((Y[:, i] - Y[:, i].mean()) ** 2).sum()
            for i, t in enumerate(targets)}


# --------------------------------------------------------------------------
# Assignment 2: evaluate a model on both CV setups
# --------------------------------------------------------------------------
def evaluate(make_model, X, df):
    """Run the same model on the Assignment 1 GroupKFold and on leave-one-State-out."""
    oof_group, score_group, _ = cross_validate(make_model, X, df, fold_col="fold")
    oof_state, score_state, _ = cross_validate(make_model, X, df, fold_col="fold_state")
    return {"groupkfold": score_group, "state_cv": score_state,
            "oof_group": oof_group, "oof_state": oof_state}


# --------------------------------------------------------------------------
# Assignment 2: DINOv2 features
# --------------------------------------------------------------------------
def tile_crops(im, grid, prep):
    """Cut an image into a rows x cols grid of tiles and prepare each tile."""
    rows, cols = grid
    tw, th = im.size[0] // cols, im.size[1] // rows
    return [prep(im.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th)))
            for r in range(rows) for c in range(cols)]


def extract_dinov2_features(df, root="data", name="facebook/dinov2-small", batch_size=16, tile=448,
                            grid=(1, 2), green_pool=False, flips=False, keep_tiles=False, device=None):
    """Frozen DINOv2 features for each image.

    The image is cut into a grid of tiles, rows x cols. The default (1, 2) gives the same
    left and right halves as extract_cnn_features. Each tile is resized to tile x tile.
    448 and 224 are multiples of the 14 pixel patch size.
    The feature of a tile is the CLS token joined with the mean of the patch tokens,
    as in the DINOv2 paper. The tiles of an image are averaged.

    green_pool=True adds a third part: a weighted mean of the patch tokens, where the
    weight of a patch is its share of green pixels (g > r and g > b, the cover measure
    from our Assignment 1 EDA). Patches with plants count more than soil and shadow.

    flips=True also runs each tile flipped left-right and up-down and averages the three.

    keep_tiles=True returns the feature of every tile, shape images x tiles x features,
    instead of their mean. We use it for the heatmaps.

    name can also be a local folder, which is how we load the model on Kaggle.
    """
    import torch
    import torch.nn.functional as F
    from torchvision import transforms as T
    from transformers import AutoModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = AutoModel.from_pretrained(name).eval().to(device)
    prep = T.Compose([T.Resize((tile, tile)), T.ToTensor()])
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    patch = net.config.patch_size
    n_tiles = grid[0] * grid[1]

    feats, paths = [], list(df["image_path"])
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            crops = []
            for p in paths[i:i + batch_size]:
                crops += tile_crops(Image.open(f"{root}/{p}").convert("RGB"), grid, prep)
            x = torch.stack(crops).to(device)
            views = [x, x.flip(-1), x.flip(-2)] if flips else [x]
            outs = []
            for v in views:
                tokens = net(pixel_values=norm(v)).last_hidden_state
                parts = [tokens[:, 0], tokens[:, 1:].mean(1)]
                if green_pool:
                    r, g, b = v[:, 0], v[:, 1], v[:, 2]
                    green = ((g > r) & (g > b)).float().unsqueeze(1)
                    w = F.avg_pool2d(green, patch).flatten(1) + 1e-6  # share of green pixels per patch
                    w = w / w.sum(1, keepdim=True)
                    parts.append((tokens[:, 1:] * w.unsqueeze(-1)).sum(1))
                outs.append(torch.cat(parts, dim=1))
            out = torch.stack(outs).mean(0).cpu().numpy()
            out = out.reshape(-1, n_tiles, out.shape[-1])
            feats.append(out if keep_tiles else out.mean(1))
    if keep_tiles:
        return np.concatenate(feats)
    return pd.DataFrame(np.vstack(feats), index=df.index)


def extract_clip_features(df, root="data", name="openai/clip-vit-base-patch16", batch_size=4, tile=224,
                          grid=(2, 4), flips=False, device=None):
    """Frozen CLIP image features, with the same tiles and flips as extract_dinov2_features.

    The feature of a tile is CLIP's pooled image output joined with the mean of the patch tokens.
    CLIP was trained at 224x224, so we keep that size for each tile.
    """
    import torch
    from torchvision import transforms as T
    from transformers import CLIPVisionModel

    from transformers.utils import logging

    logging.set_verbosity_error()  # the CLIP checkpoint also holds the text model, which we do not load
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = CLIPVisionModel.from_pretrained(name).eval().to(device)
    prep = T.Compose([T.Resize((tile, tile)), T.ToTensor()])
    norm = T.Normalize([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])
    n_tiles = grid[0] * grid[1]

    feats, paths = [], list(df["image_path"])
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            crops = []
            for p in paths[i:i + batch_size]:
                crops += tile_crops(Image.open(f"{root}/{p}").convert("RGB"), grid, prep)
            x = torch.stack(crops).to(device)
            views = [x, x.flip(-1), x.flip(-2)] if flips else [x]
            outs = []
            for v in views:
                o = net(pixel_values=norm(v))
                outs.append(torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], dim=1))
            out = torch.stack(outs).mean(0).cpu().numpy()
            feats.append(out.reshape(-1, n_tiles, out.shape[-1]).mean(1))
    return pd.DataFrame(np.vstack(feats), index=df.index)


# --------------------------------------------------------------------------
# Assignment 2: other models on top of the features
# --------------------------------------------------------------------------
class ScaledHead:
    """Scale X and Y, fit any sklearn regressor, then return predictions in grams, clipped at 0.

    make_estimator builds a new regressor for each fit. We use it to try SVR,
    Kernel Ridge and an MLP on the DINOv2 features.
    """

    def __init__(self, make_estimator):
        self.make_estimator = make_estimator

    def fit(self, X, Y):
        Y = np.asarray(Y, dtype=float)
        self.x_scaler_ = StandardScaler().fit(X)
        self.y_mean_, self.y_std_ = Y.mean(axis=0), Y.std(axis=0)
        Z = (Y - self.y_mean_) / self.y_std_
        self.model_ = self.make_estimator().fit(self.x_scaler_.transform(X), Z)
        return self

    def predict(self, X):
        p = self.model_.predict(self.x_scaler_.transform(X)) * self.y_std_ + self.y_mean_
        return np.clip(p, 0, None)


# --------------------------------------------------------------------------
# Assignment 2: stretch predictions away from the mean (our own idea)
# --------------------------------------------------------------------------
class Stretch:
    """Fit a model, then move its predictions away from the training mean.

    p_new = mean + slope * (p - mean), clipped at 0.
    factor=None learns one slope per target. Inside the training data we make
    out-of-fold predictions with an inner 5-fold split and fit the true values on them.
    A number uses that slope for all targets.
    keep_sums=True stretches only Green, Dead and Clover and rebuilds GDM and Total,
    so the predictions still add up.
    """

    def __init__(self, make_model, factor=None, keep_sums=False, inner_splits=5):
        self.make_model = make_model
        self.factor = factor
        self.keep_sums = keep_sums
        self.inner_splits = inner_splits

    def fit(self, X, Y):
        from sklearn.model_selection import KFold

        X, Y = np.asarray(X), np.asarray(Y, dtype=float)
        self.model_ = self.make_model().fit(X, Y)
        self.mean_ = Y.mean(axis=0)
        if self.factor is None:
            inner = np.zeros_like(Y)
            for tr, va in KFold(self.inner_splits, shuffle=True, random_state=42).split(X):
                inner[va] = self.make_model().fit(X[tr], Y[tr]).predict(X[va])
            d = inner - inner.mean(axis=0)
            self.slope_ = (d * (Y - self.mean_)).sum(axis=0) / (d ** 2).sum(axis=0)
        else:
            self.slope_ = np.full(Y.shape[1], float(self.factor))
        return self

    def predict(self, X):
        p = self.model_.predict(np.asarray(X))
        p = np.clip(self.mean_ + self.slope_ * (p - self.mean_), 0, None)
        return derive_from_base(p[:, BASE_IDX]) if self.keep_sums else p


# --------------------------------------------------------------------------
# Assignment 2: predict Height and NDVI first, then biomass (our own idea)
# --------------------------------------------------------------------------
class HeightFirst:
    """Predict Height and NDVI from the image features, then use them as two extra features.

    Height and NDVI exist only in train. So the last two columns of X hold the true
    Height and NDVI. fit uses them as targets for the first model. predict never reads them,
    it predicts them from the image features. On test data they can be zeros.

    Inside the training data the extra features are out-of-fold predictions from an inner
    5-fold split, so the biomass model learns from guesses as noisy as the ones it gets at test time.
    Both features are scaled and multiplied by weight. A larger weight means less shrinkage
    for them in Ridge. weight=0 gives back the plain Ridge model.
    oracle=True uses the true values in fit and predict. That is only an upper bound,
    it cannot be used at test time.
    """

    def __init__(self, alpha=1000, aux_alpha=1000, weight=1.0, oracle=False, inner_splits=5):
        self.alpha = alpha
        self.aux_alpha = aux_alpha
        self.weight = weight
        self.oracle = oracle
        self.inner_splits = inner_splits

    def _aux_model(self):
        return make_pipeline(StandardScaler(), Ridge(alpha=self.aux_alpha))

    def _join(self, X, A):
        return np.hstack([self.x_scaler_.transform(X), self.weight * self.a_scaler_.transform(A)])

    def fit(self, X, Y):
        from sklearn.model_selection import KFold

        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        X, A = X[:, :-2], X[:, -2:]
        if self.oracle:
            A_used = A
        else:
            A_used = np.zeros_like(A)
            for tr, va in KFold(self.inner_splits, shuffle=True, random_state=42).split(X):
                A_used[va] = self._aux_model().fit(X[tr], A[tr]).predict(X[va])
            self.aux_ = self._aux_model().fit(X, A)
        self.x_scaler_ = StandardScaler().fit(X)
        self.a_scaler_ = StandardScaler().fit(A_used)
        self.model_ = Ridge(alpha=self.alpha).fit(self._join(X, A_used), Y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        X, A = X[:, :-2], X[:, -2:]
        if not self.oracle:
            A = self.aux_.predict(X)
        return np.clip(self.model_.predict(self._join(X, A)), 0, None)

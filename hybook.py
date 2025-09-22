"""
Implementation of a PyTorch-based recommender.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple, TypeAlias

import numpy as np
from lenskit.data import Dataset, ItemList, MatrixRelationshipSet, QueryInput, RecQuery, Vocabulary
from lenskit.logging import get_logger, item_progress
from lenskit.pipeline import Component
from lenskit.training import IterativeTraining, TrainingOptions
from scipy.sparse import csr_array

import torch
import torch.nn.functional as F
from torch import nn
from torch.linalg import vecdot
from torch.optim import AdamW

# I want a logger for information
_log = get_logger(__name__)

DataComp: TypeAlias = Literal["authors", "genres", "subjects"]


@dataclass
class BookTagMFConfig:
    embedding_size: int
    """
    The dimension of the embedding space (number of latent features).
    """
    batch_size: int = 8192
    """
    Training batch size.
    """
    learning_rate: float = 0.001
    """
    The learning rate for training.
    """
    epochs: int = 5
    """
    Training epochs.
    """
    reg: float = 0.01
    """
    The AdamW regularization strength.
    """
    components: Literal["all", "none"] | list[DataComp] = "all"
    """
    The components of the model to enable.
    """
    loss: Literal["bpr", "logistic"] = "bpr"
    """
    Loss function to use for training.
    """
    negative_weighting: Literal["uniform", "popularity"] = "uniform"
    """
    Weighting strategy for negative sampling.
    """
    negative_count: int = 1
    """
    The number of negatives to sample for each positive user.
    """

    def component_enabled(self, component: DataComp) -> bool:
        """
        Query whether a component is enabled in the configuration.
        """
        return self.components == "all" or component in self.components


@dataclass
class BookData:
    """
    Capture data about books that is saved after training because
    we need it for inference.
    """

    # user and item indices
    users: Vocabulary
    items: Vocabulary

    # item-author matrix
    author_mat: csr_array | None
    # item-genre matrix
    genre_mat: csr_array | None
    # item-subject matrix
    subject_mat: csr_array | None

    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def n_authors(self) -> int:
        if self.author_mat is not None:
            assert self.author_mat.shape is not None
            return self.author_mat.shape[1]
        else:
            return 0

    @property
    def n_genres(self) -> int:
        if self.genre_mat is not None:
            assert self.genre_mat.shape is not None
            return self.genre_mat.shape[1]
        else:
            return 0

    @property
    def n_subjects(self) -> int:
        if self.subject_mat is not None:
            assert self.subject_mat.shape is not None
            return self.subject_mat.shape[1]
        else:
            return 0

    def book_authors(self, books) -> ItemTags | None:
        if self.author_mat is not None:
            return ItemTags.from_items(self.author_mat, books)

    def book_genres(self, books) -> ItemTags | None:
        if self.genre_mat is not None:
            return ItemTags.from_items(self.genre_mat, books)

    def book_subjects(self, books) -> ItemTags | None:
        if self.subject_mat is not None:
            return ItemTags.from_items(self.subject_mat, books)


class HybridBookModel(nn.Module):
    """
    Torch module that defines the hybrid matrix factorization model.

    Args:
        data(BookData): the book metadata for content-based embeddings
        n_feats(int): the embedding dimension
        user_bias(bool): whether to include a user bias term
    """

    book_data: BookData
    n_users: int
    n_items: int
    n_tags: int
    e_size: int

    u_bias: nn.Embedding | None
    i_bias: nn.Embedding
    u_embed: nn.Embedding
    i_embed: nn.Embedding
    a_embed: nn.EmbeddingBag | None
    g_embed: nn.EmbeddingBag | None
    s_embed: nn.EmbeddingBag | None

    def __init__(self, data: BookData, e_size: int, user_bias: bool, rng: torch.Generator):
        super().__init__()
        self.book_data = data
        self.e_size = e_size

        # user and item bias terms
        if user_bias:
            self.u_bias = nn.Embedding(data.n_users, 1)
        else:
            self.u_bias = None
        self.i_bias = nn.Embedding(data.n_items, 1)

        # user and item embeddings
        self.u_embed = nn.Embedding(data.n_users, e_size)
        self.i_embed = nn.Embedding(data.n_items, e_size)

        # author and genre embeddings
        if data.n_authors:
            self.a_embed = nn.EmbeddingBag(data.n_authors, e_size)
        else:
            self.a_embed = None
        if data.n_genres:
            self.g_embed = nn.EmbeddingBag(data.n_genres, e_size)
        else:
            self.g_embed = None
        if data.n_subjects:
            self.s_embed = nn.EmbeddingBag(data.n_subjects, e_size)
        else:
            self.s_embed = None

        # initialize values
        if self.u_bias is not None:
            nn.init.normal_(self.u_bias.weight.data, std=0.05, generator=rng)
        nn.init.normal_(self.i_bias.weight.data, std=0.05, generator=rng)
        nn.init.normal_(self.u_embed.weight.data, std=0.05, generator=rng)
        nn.init.normal_(self.i_embed.weight.data, std=0.05, generator=rng)
        if self.a_embed is not None:
            nn.init.normal_(self.a_embed.weight.data, std=0.05, generator=rng)
        if self.g_embed is not None:
            nn.init.normal_(self.g_embed.weight.data, std=0.05, generator=rng)
        if self.s_embed is not None:
            nn.init.normal_(self.s_embed.weight.data, std=0.05, generator=rng)

    @property
    def device(self):
        return self.i_bias.weight.data.device

    def forward(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        authors: ItemTags | None,
        genres: ItemTags | None,
        subjects: ItemTags | None,
    ):
        ub, uvec = self._user_rep(users)
        ib, ivec = self._item_rep(items, authors, genres, subjects)

        score = ib + ub + vecdot(uvec, ivec)

        return score

    def _user_rep(self, ut):
        ub = 0.0
        if self.u_bias is not None:
            ub = self.u_bias(ut).reshape(ut.shape)

        uvec = self.u_embed(ut)

        return ub, uvec

    def _item_rep(
        self,
        it: torch.Tensor,
        authors: ItemTags | None,
        genres: ItemTags | None,
        subjects: ItemTags | None,
    ):
        ib = self.i_bias(it).reshape(it.shape)

        ivec = self.i_embed(it)
        if authors is not None and self.a_embed is not None:
            avec = self.a_embed(authors.tag_ids, authors.offsets)
            ivec = ivec + avec.reshape(ivec.shape)
        if genres is not None and self.g_embed is not None:
            gvec = self.g_embed(genres.tag_ids, genres.offsets)
            ivec = ivec + gvec.reshape(ivec.shape)
        if subjects is not None and self.s_embed is not None:
            svec = self.s_embed(subjects.tag_ids, subjects.offsets)
            ivec = ivec + svec.reshape(ivec.shape)

        return ib, ivec


class BookTagMFScorer(IterativeTraining, Component):
    """
    Implementation of a tag-aware hybrid MF in PyTorch.
    """

    config: BookTagMFConfig

    book_data: BookData
    model: HybridBookModel

    def training_loop(
        self, data: Dataset, options: TrainingOptions
    ) -> Generator[dict[str, float], None, None]:
        # set up data and model
        train_ctx = self._prepare_data(data, options)
        self._prepare_model(train_ctx)

        # delegate to the inner training loop
        return self._training_loop_impl(train_ctx)

    def _training_loop_impl(self, data: BookTrainContext):
        for epoch in range(1, self.config.epochs + 1):
            _log.info("beginning epoch", epoch=epoch)

            self._train_iter(data)

            unorm = torch.linalg.norm(self.model.u_embed.weight.data).item()
            inorm = torch.linalg.norm(self.model.i_embed.weight.data).item()
            # report metrics to training parent
            yield {"user_norm": unorm, "item_norm": inorm}

        _log.info("finalizing trained model")
        self._finalize()

    def _prepare_data(self, data: Dataset, options: TrainingOptions) -> BookTrainContext:
        "Set up a training data structure for the TagMF (SVDFeature) model."
        # get the rating matrix; COO format is good for SGD training.
        # we will get it in native Torch format.
        interactions = data.interactions().matrix()
        inter_mat = interactions.coo_structure()

        # extract the components: row, column, value.
        rm_users = inter_mat.row_numbers
        rm_items = inter_mat.col_numbers

        # get the "tag" matrices
        if self.config.component_enabled("authors"):
            au_matrix = data.relationships("authorship").matrix().scipy()
            assert isinstance(au_matrix, csr_array)
        else:
            au_matrix = None
        if self.config.component_enabled("genres"):
            bg_matrix = data.entities("item").attribute("genres").scipy()
            assert isinstance(bg_matrix, csr_array)
        else:
            bg_matrix = None
        if self.config.component_enabled("subjects"):
            sh_matrix = data.entities("item").attribute("subjects").scipy()
            assert isinstance(sh_matrix, csr_array)
        else:
            sh_matrix = None

        # save data we learned at this stage
        self.users = data.users
        self.items = data.items
        self.book_data = BookData(self.users, self.items, au_matrix, bg_matrix, sh_matrix)

        device = options.configured_device(gpu_default=True)

        # create the trainign data structure
        return BookTrainContext(
            config=self.config,
            device=device,
            rng=options.random_generator(),
            book_data=self.book_data,
            interactions=interactions,
            users=rm_users,
            pos_items=rm_items,
            batch_size=self.config.batch_size,
        )

    def _prepare_model(self, context: BookTrainContext):
        torch_rng = torch.Generator()
        i32 = np.iinfo(np.int32)
        torch_rng.manual_seed(int(context.rng.integers(i32.min, i32.max)))

        self.model = HybridBookModel(
            context.book_data,
            self.config.embedding_size,
            self.config.loss != "bpr",
            torch_rng,
        )

        _log.info("preparing to train on %s", context.device)
        # move device to model
        self.model = self.model.to(context.device)
        # put model in training mode
        self.model.train(True)
        # set up the loss and optimizer
        match self.config.loss:
            case "bpr":
                context.loss = loss_bpr
            case "logistic":
                context.loss = loss_logistic
            case _:
                raise ValueError(f"invalid loss {self.config.loss}")
        context.opt = AdamW(
            self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.reg
        )

    def _finalize(self):
        "Finalize model training"
        self.model.eval()

    def to(self, device):
        "Move the model to a different device."
        self.model = self.model.to(device)
        return self

    def _train_iter(self, context: BookTrainContext):
        """
        Run one iteration of the recommender training.
        """
        assert context.loss is not None
        assert context.opt is not None

        # permute and copy the training data
        epoch_data = context.epoch_data()
        # set up a progress bar
        with item_progress("batches", epoch_data.batch_count, {"loss": ".3f"}) as pb:
            for i in range(epoch_data.batch_count):
                # get the batch and send to the device
                batch = epoch_data.batch(i).to(context.device)

                # reset the optimizer
                context.opt.zero_grad()

                # compute scores and loss
                pred = self.model(
                    batch.users, batch.items, batch.authors, batch.genres, batch.subjects
                )
                loss = context.loss(pred)

                # update model
                loss.backward()
                context.opt.step()

                # increment progress bar and update loss
                pb.update(loss=loss.item())

                _log.debug("batch %d has loss %s", i, loss.item())

    def __call__(self, query: QueryInput, items: ItemList) -> ItemList:
        """
        Generate item scores for a user.

        Note that user and items are both user and item IDs, not positions.
        """

        # make sure the query is in a known / usable format
        query = RecQuery.create(query)

        # if we have no user ID, we cannot score items
        if query.user_id is None:
            return ItemList(items, scores=np.nan)

        # look up the user row in the embedding matrix
        u_row = self.users.number(query.user_id)
        u_tensor = torch.IntTensor([u_row])
        # make sure it's on the right device
        u_tensor = u_tensor.to(self.model.device)

        # look up the item columns in the embedding matrix
        i_cols = items.numbers(vocabulary=self.items, missing="negative")

        # unknown items will have column -1 - limit to the
        # ones we know, and remember which item IDs those are
        scorable_mask = i_cols >= 0
        i_cols = i_cols[scorable_mask]
        i_tensor = torch.from_numpy(i_cols)
        # make sure it's on the right device
        i_tensor = i_tensor.to(self.model.device)

        authors = self.book_data.book_authors(i_cols)
        if authors is not None:
            authors = authors.to(self.model.device)
        genres = self.book_data.book_genres(i_cols)
        if genres is not None:
            genres = genres.to(self.model.device)
        subjects = self.book_data.book_subjects(i_cols)
        if subjects is not None:
            subjects = subjects.to(self.model.device)

        # get scores
        with torch.inference_mode():
            scores = self.model(u_tensor, i_tensor, authors, genres, subjects).to("cpu")

        # initialize output score array, fill with missing
        full_scores = np.full(len(items), np.nan, dtype=np.float32)
        # fill in scores for scorable items
        full_scores[scorable_mask] = scores.cpu()

        # return the result!
        return ItemList(items, scores=full_scores)


@dataclass
class BookTrainContext:
    """
    Class capturing hybrid MF training data/context.
    """

    config: BookTagMFConfig
    device: str
    rng: np.random.Generator
    book_data: BookData

    # consumption data
    interactions: MatrixRelationshipSet
    users: np.ndarray
    pos_items: np.ndarray

    batch_size: int

    loss: Callable[[torch.Tensor], torch.Tensor] | None = None
    """
    The training loss function.
    """
    opt: torch.optim.Optimizer | None = None
    """
    The training optimizer.
    """

    @property
    def n_samples(self):
        return len(self.users)

    @property
    def batch_count(self):
        return math.ceil(self.n_samples / self.batch_size)

    def epoch_data(self) -> SampleEpochData:
        """
        Get an epoch.
        """
        perm = self.rng.permutation(self.n_samples)
        return SampleEpochData(self, perm)


@dataclass
class SampleEpochData:
    """
    Permuted data for a single epoch of sampled training.
    """

    data: BookTrainContext
    permutation: np.ndarray

    @property
    def n_samples(self):
        return self.data.n_samples

    @property
    def batch_size(self):
        return self.data.batch_size

    @property
    def batch_count(self):
        return math.ceil(self.n_samples / self.batch_size)

    def batch(self, batchno: int) -> Batch:
        start = batchno * self.batch_size
        end = min(start + self.batch_size, self.n_samples)
        size = end - start

        # find the rows for this sample
        rows = self.permutation[start:end]

        # get user IDs
        uv = self.data.users[rows].reshape((size, 1))

        # we will get a pair of items for each user - initialize array
        iv = np.empty((size, 1 + self.data.config.negative_count), dtype="int32")
        # get positive item IDs
        iv[:, 0] = self.data.pos_items[rows]
        # get negative item IDs
        # it only works with vectors, not matrices, of user ids, so get column
        iv[:, 1:] = self.data.interactions.sample_negatives(
            uv[0, :],
            weighting=self.data.config.negative_weighting,
            n=self.data.config.negative_count,
        )

        authors = self.data.book_data.book_authors(iv.ravel())
        genres = self.data.book_data.book_genres(iv.ravel())
        subjects = self.data.book_data.book_subjects(iv.ravel())

        # we're done, send to torch and return
        return Batch(torch.from_numpy(uv), torch.from_numpy(iv), authors, genres, subjects)


class ItemTags(NamedTuple):
    """
    Item tags suitable for input to an EmbeddingBag.
    """

    tag_ids: torch.Tensor
    offsets: torch.Tensor

    @classmethod
    def from_items(cls, tag_matrix: csr_array, items: np.ndarray):
        # a CSR matrix is exactly what the embeding bag needs
        # so let's get the rows for these items…
        tmat = tag_matrix[items, :]
        assert isinstance(tmat, csr_array)
        # … and now convert to NumPy and return
        return cls(
            torch.from_numpy(tmat.indices[: tmat.nnz]),
            torch.from_numpy(tmat.indptr[:-1]),
        )

    def to(self, dev):
        """
        Move the tag data to a device.
        """
        return ItemTags(self.tag_ids.to(dev), self.offsets.to(dev))


@dataclass
class Batch:
    "Representation of a single batch."

    "The user IDs (B,1)"
    users: torch.Tensor
    "The item IDs (B,2); column 0 is positive, 1 negative"
    items: torch.Tensor

    authors: ItemTags | None
    genres: ItemTags | None
    subjects: ItemTags | None

    def to(self, dev):
        "move this batch to a device"
        return replace(
            self,
            users=self.users.to(dev),
            items=self.items.to(dev),
            authors=self.authors.to(dev) if self.authors is not None else None,
            genres=self.genres.to(dev) if self.genres is not None else None,
            subjects=self.subjects.to(dev) if self.subjects is not None else None,
        )


def loss_mse(X: torch.Tensor):
    """
    MSE loss function for paired predictions.

    This loss function does not require a separate label tensor, because the
    labels are implicit in the structure. :math:`X` has shape (B, 2), where
    column 0 is scores for positive observations and column 1 is scores for
    negative observations.

    Args:
        X(torch.Tensor):
            A tensor of shape (B, 2) storing the prediction scores (in log
            odds).

    Returns:
        torch.Tensor:
            A tensor of shape () with the MSE for the prediction scores.
    """
    # Set up target values of 1/0
    Y = torch.zeros_like(X)
    Y[:, 0] = 1
    Y = Y.to(X.device)

    # Now compute squared error
    sqerr = torch.square(Y - X)

    # And MSE
    n = X.shape[0]
    return sqerr.sum() / (n * 2)


def loss_logistic(X: torch.Tensor):
    """
    Logistic loss function for paired predictions.

    This loss function does not require a separate label tensor, because the
    labels are implicit in the structure. :math:`X` has shape (B, 2), where
    column 0 is scores for positive observations and column 1 is scores for
    negative observations.

    Args:
        X(torch.Tensor):
            A tensor of shape (B, 2) storing the prediction scores (in log
            odds).

    Returns:
        torch.Tensor:
            A tensor of shape () with the negative log likelihood for the
            prediction scores.
    """
    # X is the log odds of 1, but we need column 1 to be the log odds of 0. If
    # we multiply column 0 by 1, and 1 by -1, we will get a new tensor where
    # each element is the log odds of the corresponding rating value, not the
    # always log odds of 1.  A tensor of shape (1, 2) will broadcast with (B, 2)
    # and give us what we need.
    _B, nc = X.shape
    mult = [(1 if i == 0 else -1) for i in range(nc)]
    mult = torch.Tensor(mult).reshape((1, nc)).to(X.device)
    Xlo = X * mult

    # Now logsigmoid will convert log odds to log likelihoods
    Xnll = -F.logsigmoid(Xlo)

    # And now we compute the mean negative log likelihood for this batch
    # The total *observations* is n * 2, but since they are always in pairs,
    # dividing by n will suffice to ensure consistent optimization across batches.
    n = X.shape[0]
    return Xnll.sum() / n


def loss_bpr(X: torch.Tensor):
    """
    BPR loss function for paired predictions.

    This loss function does not require a separate label tensor, because the
    labels are implicit in the structure. :math:`X` has shape (B, 2), where
    column 0 is scores for positive observations and column 1 is scores for
    negative observations.

    Args:
        X(torch.Tensor):
            A tensor of shape (B, 2) storing the prediction scores (in log
            odds).

    Returns:
        torch.Tensor:
            A tensor of shape () with the negative log likelihood for the
            prediction scores.
    """
    # For a pair (i, j), we have their scores in columns 0 and 1.
    # The BPR scoring formula is the difference in these scores: i - j
    Xscore = X[:, :1] - X[:, 1:]

    # Now logsigmoid will convert that score to a log likelihood
    Xnll = -F.logsigmoid(Xscore)

    # And now we compute the mean of the negative log likelihoods for this batch
    n = X.shape[0]
    return Xnll.sum() / n

"""Features of candidate user-item pairs, for a ranker to learn from.

A feature component is fitted on interactions and turns candidate ``pairs`` -- shape
``(n_pairs, 2)``, laid out like the ``X`` of ``fit`` -- into a float matrix with one row per
pair. Everything here is numpy: a DataFrame is accepted wherever a table is, and its
column names are kept, but pandas is never imported.

Inside a recommender constructed with ``time=True``, interactions and pairs carry a third
column, the time: of an interaction, or the time a pair is ranked as of, missing where
the latest data is wanted. Components that do not read time ignore it.

The query context of each pair -- the request-time columns that follow the system ones in
the ``X`` of ``fit`` and ``recommend`` -- travels beside the pairs rather than in them, so
the layout above never changes: a :class:`~skrecsys.compose.Cascade` passes it to every
component as ``transform(..., context=...)``. Only a :class:`JoinDynamicFeatures` keyed by
``"context"`` reads it; the others ignore it.
"""

from collections.abc import Callable
from typing import Self, TypeAlias, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse as sp
from sklearn.base import BaseEstimator
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.utils.validation import check_array, check_is_fitted

from skrecsys.base import (
    FeaturesMixin,
    fit_clone,
    is_features,
    is_recommender,
    predict_pairs,
)
from skrecsys.compose._candidates import stack_columns
from skrecsys.compose._named import (
    ComponentList,
    check_component_list,
    name_components,
    nested_params,
    set_nested_params,
)
from skrecsys.typing import (
    FeatureNamer,
    Features,
    Recommender,
    clone_as,
    override,
)
from skrecsys.utils._param_validation import check_component, check_int, check_real
from skrecsys.utils.validation import (
    check_interactions,
    check_rows,
    check_times,
    drop_time,
    factorize,
    lookup_ids,
)

_KINDS = ("user", "item")

#: The columns of ``pairs``: identifiers, then the time when there is one.
_PAIR_COLUMNS = ("user", "item", "time")

#: What a :class:`JoinDynamicFeatures` key may be built from: the columns of ``pairs``,
#: and the query context, which stands for all of its columns.
_KEY_PARTS = (*_PAIR_COLUMNS, "context")

#: The part of a key that is the query context rather than a column of ``pairs``.
_CONTEXT_PART = _KEY_PARTS.index("context")

#: The column of ``pairs`` that holds the time, when there is one.
_TIME_COLUMN = 2

#: How an error names what a :class:`ConcatFeatures` holds.
_FEATURE_KIND = "a feature component"

#: A joined table holds an identifier column and at least one feature column.
_MIN_TABLE_COLUMNS = 2

#: Pairs a :class:`TopicAffinity` gathers the topics of at a time, which bounds its memory.
_PAIRS_PER_CHUNK = 1 << 16

#: What ``transform`` returns: one row per pair, one column per feature.
_MATRIX_NDIM = 2


def check_pairs(pairs: ArrayLike) -> NDArray[np.generic]:
    """Validate candidate pairs: ``(n_pairs, 2)`` identifiers, or ``(n_pairs, 3)`` with time."""
    arr = check_array(pairs, dtype=None, ensure_all_finite=False, ensure_min_samples=0)
    if arr.shape[1] not in (len(_KINDS), len(_PAIR_COLUMNS)):
        raise ValueError(
            "pairs must have 2 columns (user, item identifiers) or 3 (user, item, time), "
            f"got {arr.shape[1]}."
        )
    return arr


def pair_ids(pairs: ArrayLike) -> NDArray[np.generic]:
    """The identifier columns of candidate pairs, shape ``(n_pairs, 2)``."""
    return drop_time(check_pairs(pairs))


def pair_times(pairs: NDArray[np.generic]) -> NDArray[np.generic]:
    """The times of validated candidate pairs, missing where the latest data is wanted."""
    if pairs.shape[1] != len(_PAIR_COLUMNS):
        raise ValueError(
            "pairs carry no time; construct the recommender with time=True and fit it on "
            "[user, item, time] rows."
        )
    return check_times(pairs[:, _TIME_COLUMN], name="pair times", allow_missing=True)


def _untimed(X: ArrayLike) -> ArrayLike:
    """Interactions without their time column, for a part that does not read time."""
    arr = check_rows(X)
    return drop_time(arr) if arr.shape[1] == len(_PAIR_COLUMNS) else X


def check_context(context: ArrayLike | None, n_pairs: int, owner: str) -> NDArray[np.generic]:
    """The query context of ``n_pairs`` pairs, as a matrix with one row per pair."""
    if context is None:
        raise ValueError(
            f"{owner} reads the query context, and these pairs have none: fit the Cascade "
            "on X with context columns after the system ones."
        )
    arr = np.asarray(context)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != _MATRIX_NDIM or len(arr) != n_pairs:
        raise ValueError(
            f"context must have shape ({n_pairs}, n_context), got {np.shape(context)}."
        )
    return arr


def _check_kind(kind: str) -> int:
    """The column of ``pairs`` that ``kind`` reads."""
    if kind not in _KINDS:
        raise ValueError(f"kind must be 'user' or 'item', got {kind!r}.")
    return _KINDS.index(kind)


def _check_kinds(kind: str | tuple[str, ...]) -> tuple[int, ...]:
    """The columns of ``pairs`` a :class:`JoinDynamicFeatures` key reads, in order.

    One part, a tuple of distinct parts, or distinct parts joined by ``"-"``; the parts
    are ``"user"``, ``"item"``, ``"time"`` and ``"context"``.
    """
    parts = tuple(kind.split("-")) if isinstance(kind, str) else kind
    if (
        not isinstance(parts, tuple | list)
        or not parts
        or any(p not in _KEY_PARTS for p in parts)
        or len(set(parts)) != len(parts)
    ):
        raise ValueError(
            "kind must be 'user', 'item', 'time', 'context', or a tuple of distinct ones of "
            "them or those joined by '-', such as ('item', 'time') or 'item-context'; "
            f"got {kind!r}."
        )
    return tuple(_KEY_PARTS.index(p) for p in parts)


def _distinct_rows(
    columns: list[NDArray[np.generic]],
) -> tuple[NDArray[np.generic], NDArray[np.intp]]:
    """Distinct rows of ``columns`` side by side, sorted column by column, and each row's."""
    uniques, codes = zip(*(factorize(column) for column in columns), strict=True)
    key = np.zeros(len(columns[0]), dtype=np.int64)
    for u, c in zip(uniques, codes, strict=True):
        key = key * len(u) + c
    distinct, positions = factorize(key)
    keys = distinct.astype(np.int64, copy=False)
    stacked = []
    for u in reversed(uniques):
        stacked.append(u[keys % len(u)])
        keys = keys // len(u)
    return stack_columns(stacked[::-1]), positions


class JoinStaticFeatures(FeaturesMixin, BaseEstimator):
    """Join a fixed table of user or item features onto each pair.

    Parameters
    ----------
    kind : {"user", "item"}, default="user"
        Whether the table is keyed by the user or by the item of a pair.
    values : array-like of shape (n_rows, 1 + n_features)
        Column 0 holds the identifiers, the others the features, which must be numeric.
        A DataFrame's column names become the feature names. Identifiers must be
        distinct and need not match the fitted ones.
    missing : {"nan", "error"}, default="nan"
        What an identifier absent from the table gets: a row of NaN, which tree
        rankers handle natively, or a ``ValueError``.

    Attributes
    ----------
    ids_ : ndarray of shape (n_rows,)
        Sorted identifiers of the table.
    table_ : ndarray of shape (n_rows, n_features)
        Features, in the order of ``ids_``.
    feature_names_ : ndarray of str of shape (n_features,)

    Examples
    --------
    >>> import numpy as np
    >>> from skrecsys.compose import JoinStaticFeatures
    >>> table = np.array([["a", 1.0], ["b", 2.0]], dtype=object)
    >>> join = JoinStaticFeatures("item", table).fit()
    >>> join.transform([["u1", "b"], ["u1", "z"]]).tolist()
    [[2.0], [nan]]
    """

    def __init__(self, kind: str = "user", values: ArrayLike | None = None, missing: str = "nan"):
        self.kind = kind
        self.values = values
        self.missing = missing

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Index the table; the interactions are not used."""
        del X, y
        _check_kind(self.kind)
        if self.missing not in ("nan", "error"):
            raise ValueError(f"missing must be 'nan' or 'error', got {self.missing!r}.")
        if self.values is None:
            raise ValueError("values must be a table of identifiers and features, got None.")
        table = check_array(self.values, dtype=None, ensure_all_finite=False)
        if table.shape[1] < _MIN_TABLE_COLUMNS:
            raise ValueError(
                "values must have an identifier column and at least one feature column, "
                f"got {table.shape[1]} column(s)."
            )
        ids, codes = factorize(table[:, 0])
        if len(ids) != len(table):
            raise ValueError(f"values holds duplicate {self.kind} identifiers.")
        self.ids_ = ids
        self.table_ = np.empty((len(ids), table.shape[1] - 1), dtype=np.float64)
        self.table_[codes] = table[:, 1:].astype(np.float64)
        columns = getattr(self.values, "columns", None)
        names = (
            [str(c) for c in list(columns)[1:]]
            if columns is not None
            else [f"{self.kind}_feature_{i}" for i in range(self.table_.shape[1])]
        )
        self.feature_names_ = np.asarray(names, dtype=object)
        return self

    @override
    def transform(
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        del scores, context
        check_is_fitted(self)
        ids = pair_ids(pairs)[:, _check_kind(self.kind)]
        positions, known = lookup_ids(ids, self.ids_, name=self.kind)
        if self.missing == "error" and not np.all(known):
            sample = list(ids[~known][:5])
            raise ValueError(f"No features for {self.kind} identifiers: {sample}.")
        out = np.full((len(ids), self.table_.shape[1]), np.nan)
        out[known] = self.table_[positions[known]]
        return out

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns."""
        del input_features
        check_is_fitted(self)
        return self.feature_names_.copy()


class JoinDynamicFeatures(FeaturesMixin, BaseEstimator):
    """Join user, item, pair or time features computed on demand by ``callback``.

    For features that live elsewhere -- a feature store, a cache, a model -- and cannot
    be materialized as a table when the recommender is fitted. A key that includes the
    time asks for the features as they stood when each pair is ranked, which keeps a
    ranker from learning on values that were known only later.

    Parameters
    ----------
    kind : str or tuple of str, default="user"
        What the callback is asked about, from the parts ``"user"``, ``"item"``,
        ``"time"`` and ``"context"``. A single part passes the distinct users, items or
        times of the pairs, an array of shape ``(n_distinct,)``. A tuple such as
        ``("user", "item")``, or the same parts joined by ``"-"`` such as ``"item-time"``,
        passes their distinct combinations, an array of shape ``(n_distinct, n_parts)``
        with the columns in the order of ``kind``. A key with ``"time"`` needs pairs with
        a time column, which a recommender constructed with ``time=True`` supplies.
        ``"context"`` stands for every column of the query context, in order -- so
        ``("item", "context")`` passes ``[item, context_0, context_1, ...]`` rows, and
        ``"context"`` alone always passes a matrix. A key with ``"context"`` needs a
        :class:`~skrecsys.compose.Cascade` fitted on ``X`` with context columns.
    callback : callable
        ``callback(keys) -> array-like of shape (len(keys), n_features)``, called once per
        ``transform`` with the distinct keys described by ``kind``. A time is missing --
        NaN, NaT, or ``None`` among objects -- where the latest features are wanted, as
        for ``recommend`` without ``as_of``. The cut-off is the callback's to decide; a
        point-in-time lookup returns the latest value recorded strictly before the time.
        Times stay numbers or ``datetime64``; beside identifiers of another type they are
        ``datetime64`` scalars in an ``object`` array, NaT where missing. To pickle the
        recommender, it must be a module-level function or a picklable object, not a lambda.
    n_features : int, default=None
        The width ``callback`` returns. When given, it is checked and names the features.

    Examples
    --------
    >>> import numpy as np
    >>> from skrecsys.compose import JoinDynamicFeatures
    >>> def lengths(ids):
    ...     return np.array([[len(i)] for i in ids], dtype=float)
    >>> join = JoinDynamicFeatures("user", lengths).fit()
    >>> join.transform([["ann", "a"], ["bo", "a"]]).tolist()
    [[3.0], [2.0]]
    >>> def same_initial(pairs):
    ...     return np.array([[u[0] == i[0]] for u, i in pairs], dtype=float)
    >>> join = JoinDynamicFeatures(("user", "item"), same_initial).fit()
    >>> join.transform([["ann", "a"], ["bo", "a"]]).tolist()
    [[1.0], [0.0]]

    Keyed by item and time, on pairs whose third column is the time they are ranked as
    of, NaN for the latest price:

    >>> def price(keys):
    ...     times = keys[:, 1]
    ...     return np.where(np.isnan(times) | (times > 5), 2.0, 1.0)
    >>> join = JoinDynamicFeatures("item-time", price).fit()
    >>> join.transform(np.array([[1, 7, 3], [1, 7, 9], [2, 7, np.nan]])).tolist()
    [[1.0], [2.0], [2.0]]

    Keyed by item and query context, here whether the item is on the shelf the query
    was made from:

    >>> def on_shelf(keys):
    ...     return np.array([[item[0] == shelf] for item, shelf in keys], dtype=float)
    >>> join = JoinDynamicFeatures("item-context", on_shelf).fit()
    >>> join.transform([["u", "a1"], ["u", "b1"]], context=[["a"], ["a"]]).tolist()
    [[1.0], [0.0]]
    """

    def __init__(
        self,
        kind: str | tuple[str, ...] = "user",
        callback: Callable[[NDArray[np.generic]], ArrayLike] | None = None,
        n_features: int | None = None,
    ) -> None:
        self.kind = kind
        self.callback = callback
        self.n_features = n_features

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Validate the parameters; nothing is learned."""
        del X, y
        self._check_params()
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def _check_params(self) -> tuple[tuple[int, ...], Callable[[NDArray[np.generic]], ArrayLike]]:
        columns = _check_kinds(self.kind)
        if not callable(self.callback):
            raise TypeError(f"callback must be callable, got {type(self.callback).__name__}.")
        return columns, self.callback

    @override
    def transform(
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        del scores
        columns, callback = self._check_params()
        arr = check_pairs(pairs)
        ids = drop_time(arr)
        keys: list[NDArray[np.generic]] = []
        for c in columns:
            if c == _CONTEXT_PART:
                table = check_context(context, len(arr), type(self).__name__)
                keys.extend(table[:, j] for j in range(table.shape[1]))
            else:
                keys.append(pair_times(arr) if c == _TIME_COLUMN else ids[:, c])
        if len(keys) == 1 and isinstance(self.kind, str) and columns != (_CONTEXT_PART,):
            distinct, rows = factorize(keys[0])
        else:
            distinct, rows = _distinct_rows(keys)
        values = np.asarray(callback(distinct), dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != _MATRIX_NDIM or len(values) != len(distinct):
            raise ValueError(
                f"callback must return an array of shape ({len(distinct)}, n_features), "
                f"got {values.shape}."
            )
        if self.n_features is not None and values.shape[1] != self.n_features:
            raise ValueError(
                f"callback returned {values.shape[1]} features, expected {self.n_features}."
            )
        return values[rows]

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns; needs ``n_features``."""
        del input_features
        if self.n_features is None:
            raise ValueError("Set n_features to name the features of a JoinDynamicFeatures.")
        prefix = self.kind.replace("-", "_") if isinstance(self.kind, str) else "_".join(self.kind)
        return np.asarray([f"{prefix}_feature_{i}" for i in range(self.n_features)], dtype=object)


class GeneratorScores(FeaturesMixin, BaseEstimator):
    """The score the candidate generator gave each pair, as a single feature.

    Nearly every ranker wants it: it is the whole of what the first stage knew. When a
    :class:`~skrecsys.compose.Cascade` has several generators, the scores have one column
    per generator, and so do the features.

    Parameters
    ----------
    n_generators : int, default=None
        How many generators score the pairs. When given, the width of ``scores`` is
        checked and the features are named ``generator_score_0``, ``generator_score_1``,
        and so on; otherwise a single feature is named ``generator_score``.

    Examples
    --------
    >>> from skrecsys.compose import GeneratorScores
    >>> GeneratorScores().fit().transform([["u", "a"]], scores=[0.5]).tolist()
    [[0.5]]
    >>> two = GeneratorScores(n_generators=2).fit()
    >>> two.transform([["u", "a"]], scores=[[0.5, 0.25]]).tolist()
    [[0.5, 0.25]]
    >>> two.get_feature_names_out().tolist()
    ['generator_score_0', 'generator_score_1']
    """

    def __init__(self, n_generators: int | None = None) -> None:
        self.n_generators = n_generators

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Nothing is learned."""
        del X, y
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    @override
    def transform(
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        del context
        n_pairs = len(check_pairs(pairs))
        if scores is None:
            raise ValueError("GeneratorScores needs the generator scores of the pairs.")
        values = np.asarray(scores, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != _MATRIX_NDIM or len(values) != n_pairs:
            raise ValueError(
                f"scores must have shape ({n_pairs},) or ({n_pairs}, n_generators), "
                f"got {np.shape(scores)}."
            )
        if self.n_generators is not None and values.shape[1] != self.n_generators:
            raise ValueError(
                f"scores has {values.shape[1]} generator column(s), expected "
                f"n_generators={self.n_generators}."
            )
        return values

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns."""
        del input_features
        if self.n_generators is None:
            return np.asarray(["generator_score"], dtype=object)
        return np.asarray([f"generator_score_{i}" for i in range(self.n_generators)], dtype=object)


def _needs_interactions(component: object, X: ArrayLike | None) -> ArrayLike:
    """``X``, which a component that learns from interactions cannot be fitted without."""
    if X is None:
        raise ValueError(f"{type(component).__name__} learns from interactions; fit it on X.")
    return X


def _own_interactions(interactions: ArrayLike) -> tuple[NDArray[np.generic], NDArray[np.generic]]:
    """Users and items of the ``interactions`` a component was constructed with.

    Laid out like the ``X`` of ``fit``, further columns ignored. Unlike ``X`` they may be
    empty -- no rows, or nothing at all: a second kind of event, such as dislikes, has
    none before the first one arrives.
    """
    if np.size(interactions) == 0:
        empty = np.empty(0, dtype=object)
        return empty, empty
    ids = drop_time(check_rows(interactions))
    if ids.shape[1] < len(_KINDS):
        raise ValueError(
            "interactions must have at least 2 columns (user identifiers, item "
            f"identifiers), got {ids.shape[1]}."
        )
    return ids[:, 0], ids[:, 1]


def _factorize(values: NDArray[np.generic]) -> tuple[NDArray[np.generic], NDArray[np.intp]]:
    """:func:`~skrecsys.utils.validation.factorize`, of identifiers there may be none of."""
    if len(values) == 0:
        return values, np.empty(0, dtype=np.intp)
    return factorize(values)


def _lookup(
    ids: NDArray[np.generic], fitted_ids: NDArray[np.generic], name: str
) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """:func:`~skrecsys.utils.validation.lookup_ids`, among identifiers there may be none of."""
    if len(fitted_ids) == 0:
        return np.zeros(len(ids), dtype=np.intp), np.zeros(len(ids), dtype=bool)
    return lookup_ids(ids, fitted_ids, name=name)


class InteractionCounts(FeaturesMixin, BaseEstimator):
    """How many interactions the user or the item of each pair had during ``fit``.

    A user's count says how much history a generator had to go on; an item's is its
    popularity. An identifier never seen during ``fit`` counts zero.

    Parameters
    ----------
    kind : {"user", "item"}, default="item"
        Whether to count the pair's user or its item.
    interactions : array-like of shape (n_interactions, 2), default=None
        Interactions to count instead of the ``X`` of ``fit``, laid out like it: events
        of another kind than the ones recommended from, such as dislikes, skips or
        impressions. They may be empty. They are counted as given, whatever ``fit`` is
        called with, so inside a :class:`~skrecsys.compose.Cascade` nothing is held out
        of them: they must not be what the ranker is labelled from.

    Attributes
    ----------
    ids_ : ndarray of shape (n_ids,)
        Sorted identifiers seen during ``fit``.
    counts_ : ndarray of shape (n_ids,)
        Interactions of each, counting a repeated pair each time.

    Examples
    --------
    >>> from skrecsys.compose import InteractionCounts
    >>> X = [["u1", "a"], ["u1", "b"], ["u2", "a"]]
    >>> InteractionCounts("item").fit(X).transform([["u9", "a"], ["u9", "z"]]).tolist()
    [[2.0], [0.0]]

    How often each item was disliked, whatever the cascade is fitted on:

    >>> dislikes = [["u1", "c"], ["u2", "c"]]
    >>> disliked = InteractionCounts("item", interactions=dislikes).fit()
    >>> disliked.transform([["u9", "c"], ["u9", "a"]]).tolist()
    [[2.0], [0.0]]
    """

    def __init__(self, kind: str = "item", *, interactions: ArrayLike | None = None) -> None:
        self.kind = kind
        self.interactions = interactions

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Count the interactions of every user or item in ``X``, or in ``interactions``."""
        column = _check_kind(self.kind)
        if self.interactions is None:
            users, items, _ = check_interactions(_needs_interactions(self, X), y)
        else:
            users, items = _own_interactions(self.interactions)
        self.ids_, codes = _factorize((users, items)[column])
        self.counts_ = np.bincount(codes, minlength=len(self.ids_)).astype(np.float64)
        return self

    @override
    def transform(
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        del scores, context
        check_is_fitted(self)
        ids = pair_ids(pairs)[:, _check_kind(self.kind)]
        positions, known = _lookup(ids, self.ids_, self.kind)
        if len(self.ids_) == 0:
            return np.zeros((len(ids), 1))
        return np.where(known, self.counts_[positions], 0.0)[:, None]

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns."""
        del input_features
        return np.asarray([f"{self.kind}_interactions"], dtype=object)


class RecommenderScores(FeaturesMixin, BaseEstimator):
    """The score another recommender gives each pair, as a single feature.

    A ranker reordering one generator's candidates learns most from a second opinion:
    a model with a different inductive bias, whose score it can weigh against the
    generator's. The recommender is fitted on the interactions the features are fitted
    on, which inside a :class:`~skrecsys.compose.Cascade` keeps it off the held-out rows
    the ranker is labelled with.

    Parameters
    ----------
    recommender : recommender
        Any recommender with ``predict``. Cloned and fitted as ``recommender_``.

    Attributes
    ----------
    recommender_ : recommender
        The fitted recommender.

    Notes
    -----
    A pair whose user or item the recommender was not fitted on scores NaN, which tree
    rankers treat as missing, rather than raising as ``predict`` would.

    Examples
    --------
    >>> from skrecsys.compose import RecommenderScores
    >>> from skrecsys.recommendation import ItemKNNRecommender
    >>> X = [["u1", "a"], ["u1", "b"], ["u2", "a"], ["u2", "c"]]
    >>> scores = RecommenderScores(ItemKNNRecommender()).fit(X)
    >>> scores.transform([["u1", "c"], ["new", "c"]]).round(3).tolist()
    [[0.707], [nan]]
    """

    def __init__(self, recommender: Recommender | None = None) -> None:
        self.recommender = recommender

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Fit a clone of ``recommender`` on the interactions ``X``."""
        check_component(self.recommender, "recommender", is_recommender, "a recommender")
        X = _untimed(_needs_interactions(self, X))
        self.recommender_ = fit_clone(cast(Recommender, self.recommender), X, y)
        return self

    @override
    def transform(
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        del scores, context
        check_is_fitted(self)
        pairs = pair_ids(pairs)
        known = lookup_ids(pairs[:, 0], self.recommender_.user_ids_, name="user")[1]
        known &= lookup_ids(pairs[:, 1], self.recommender_.item_ids_, name="item")[1]
        out = np.full(len(pairs), np.nan)
        if known.any():
            out[known] = predict_pairs(self.recommender_, pairs[known])
        return out[:, None]

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns."""
        del input_features
        return np.asarray(["recommender_score"], dtype=object)


class SegmentPopularity(FeaturesMixin, BaseEstimator):
    """How popular each pair's item is among users of the same segment as its user.

    The cold-start feature: a user with no history still has a segment -- an age band,
    a country, a signup channel -- and what their segment watches is the best guess at
    what they will. For every segmentation, ``fit`` computes the share of a segment's
    users who interacted with each item, shrunk towards the share among all users by
    ``smoothing`` pseudo-users so that a small segment does not overfit, and
    ``transform`` returns two features per segmentation: that share, and its lift, the
    share over the global share.

    Parameters
    ----------
    segments : array-like of shape (n_users, 1 + n_segmentations)
        Column 0 holds user identifiers, each further column a segment label of any
        hashable type -- the segments of one segmentation. It may name users never seen
        in ``fit``, which is the point: a cold user is looked up here. A DataFrame's
        column names name the features.
    smoothing : float, default=10.0
        Pseudo-users, interacting at the global rate, added to every segment.

    Attributes
    ----------
    share_ : list of ndarray of shape (n_segments, n_items)
        Smoothed share of each segment's users who interacted with each item, one array
        per segmentation.
    global_share_ : ndarray of shape (n_items,)
        Share of all users who interacted with each item.
    item_ids_ : ndarray of shape (n_items,)
        Sorted items seen during ``fit``.

    Notes
    -----
    A pair whose user is missing from ``segments``, or whose item was not seen during
    ``fit``, gets NaN. A segment no fitted user belongs to gets the global share.

    Examples
    --------
    >>> import numpy as np
    >>> from skrecsys.compose import SegmentPopularity
    >>> segments = np.array([["u1", "kid"], ["u2", "kid"], ["u3", "adult"], ["new", "kid"]])
    >>> X = [["u1", "a"], ["u2", "a"], ["u3", "b"]]
    >>> feats = SegmentPopularity(segments, smoothing=0.0).fit(X)
    >>> feats.transform([["new", "a"], ["new", "b"]]).round(2).tolist()
    [[1.0, 1.5], [0.0, 0.0]]
    """

    def __init__(self, segments: ArrayLike | None = None, smoothing: float = 10.0) -> None:
        self.segments = segments
        self.smoothing = smoothing

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Count what every segment interacted with in ``X``."""
        smoothing = check_real(self.smoothing, "smoothing", min_value=0)
        if self.segments is None:
            raise ValueError("segments must be a table of user identifiers and labels.")
        table = check_array(self.segments, dtype=None, ensure_all_finite=False)
        if table.shape[1] < _MIN_TABLE_COLUMNS:
            raise ValueError(
                "segments must have a user column and at least one segment column, "
                f"got {table.shape[1]} column(s)."
            )
        self.user_ids_, rows = factorize(table[:, 0])
        if len(self.user_ids_) != len(table):
            raise ValueError("segments holds duplicate user identifiers.")

        users, items, _ = check_interactions(_needs_interactions(self, X), y)
        self.item_ids_, item_codes = factorize(items)
        fitted_users, user_codes = factorize(users)
        # One count per distinct user-item pair: a share of users, not of interactions.
        pair_codes = np.unique(user_codes.astype(np.int64) * len(self.item_ids_) + item_codes)
        pair_users, pair_items = np.divmod(pair_codes, len(self.item_ids_))
        n_users = len(fitted_users)
        self.global_share_ = np.bincount(pair_items, minlength=len(self.item_ids_)) / n_users

        positions, known = lookup_ids(fitted_users, self.user_ids_, name="user")
        self.codes_ = []
        self.share_ = []
        for column in range(1, table.shape[1]):
            labels, codes = factorize(table[:, column])
            user_codes_of_table = np.empty(len(table), dtype=np.intp)
            user_codes_of_table[rows] = codes
            self.codes_.append(user_codes_of_table)
            # Users outside the table count towards the global share only.
            segment = np.full(n_users, -1, dtype=np.intp)
            segment[known] = user_codes_of_table[positions[known]]
            members = np.bincount(segment[known], minlength=len(labels)).astype(np.float64)
            pair_segment = segment[pair_users]
            inside = pair_segment >= 0
            counts = np.zeros((len(labels), len(self.item_ids_)))
            np.add.at(counts, (pair_segment[inside], pair_items[inside]), 1.0)
            share = (counts + smoothing * self.global_share_) / (members + smoothing)[:, None]
            empty = members + smoothing == 0
            share[empty] = self.global_share_
            self.share_.append(share)
        columns = getattr(self.segments, "columns", None)
        names = (
            [str(c) for c in list(columns)[1:]]
            if columns is not None
            else [f"segment_{i}" for i in range(table.shape[1] - 1)]
        )
        self.feature_names_ = np.asarray(
            [f"{name}_{what}" for name in names for what in ("share", "lift")], dtype=object
        )
        return self

    @override
    def transform(
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        del scores, context
        check_is_fitted(self)
        pairs = pair_ids(pairs)
        user_rows, user_known = lookup_ids(pairs[:, 0], self.user_ids_, name="user")
        item_cols, item_known = lookup_ids(pairs[:, 1], self.item_ids_, name="item")
        ok = user_known & item_known
        out = np.full((len(pairs), 2 * len(self.share_)), np.nan)
        global_share = self.global_share_[item_cols[ok]]
        for position, (codes, share) in enumerate(zip(self.codes_, self.share_, strict=True)):
            values = share[codes[user_rows[ok]], item_cols[ok]]
            out[ok, 2 * position] = values
            with np.errstate(divide="ignore", invalid="ignore"):
                out[ok, 2 * position + 1] = np.where(
                    global_share > 0, values / global_share, np.nan
                )
        return out

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns: a share and a lift per column."""
        del input_features
        check_is_fitted(self)
        return self.feature_names_.copy()


class ProfileAffinity(FeaturesMixin, BaseEstimator):
    """How well each pair's item matches the items its user interacted with.

    The content-based feature: ``item_features`` describes every item by attributes --
    genre flags, tag weights, an embedding of its text -- and a user's *profile* is the
    sum of the attributes of the items they interacted with. A candidate is then
    compared with the profile, which works for an item nobody has interacted with yet,
    as long as the table describes it. ``transform`` returns two features:

    - ``profile_share``: the share of the user's interactions that have each of the
      item's attributes, averaged over those attributes with the item's values as
      weights. With 0/1 flags, a film of two genres scores the mean of the shares of
      the user's history those genres hold.
    - ``profile_cosine``: the cosine between the profile and the item's attributes,
      which does not grow with how many attributes an item has.

    Parameters
    ----------
    item_features : array-like of shape (n_rows, 1 + n_attributes)
        Column 0 holds item identifiers, the others the attributes, which must be
        finite numbers and are meant to be non-negative. Identifiers must be distinct
        and need not match the fitted ones.
    interactions : array-like of shape (n_interactions, 2), default=None
        Interactions to build the profiles from instead of the ``X`` of ``fit``, laid
        out like it: events of another kind than the ones recommended from, such as
        dislikes, which make the features say how well an item matches what the user
        turned down. They may be empty. They are used as given, whatever ``fit`` is
        called with, so inside a :class:`~skrecsys.compose.Cascade` nothing is held out
        of them: they must not be what the ranker is labelled from.

    Attributes
    ----------
    ids_ : ndarray of shape (n_rows,)
        Sorted item identifiers of the table.
    table_ : ndarray of shape (n_rows, n_attributes)
        Attributes, in the order of ``ids_``.
    user_ids_ : ndarray of shape (n_users,)
        Sorted users with a profile.
    profiles_ : ndarray of shape (n_users, n_attributes)
        Summed attributes of each user's interactions, counting a repeated pair each
        time and skipping items the table lacks.
    n_interactions_ : ndarray of shape (n_users,)
        Interactions behind each profile.

    Notes
    -----
    An item the table lacks has no attributes and scores 0. A user without a profile
    gets NaN when the profiles come from ``X``, where it means the user is new, and 0
    when they come from ``interactions``, where it means the user has none of those:
    someone who disliked nothing matches nothing they disliked.

    Examples
    --------
    >>> import numpy as np
    >>> from skrecsys.compose import ProfileAffinity
    >>> genres = np.array([["a", 1, 0], ["b", 1, 1], ["c", 0, 1]], dtype=object)
    >>> X = [["u1", "a"], ["u1", "b"]]
    >>> affinity = ProfileAffinity(genres).fit(X)
    >>> affinity.transform([["u1", "a"], ["u1", "c"], ["new", "c"]]).round(2).tolist()
    [[1.0, 0.89], [0.5, 0.45], [nan, nan]]

    Against what the user turned down instead, which a user who turned nothing down
    does not match at all:

    >>> disliked = ProfileAffinity(genres, interactions=[["u1", "c"]]).fit()
    >>> disliked.transform([["u1", "b"], ["new", "b"]]).round(2).tolist()
    [[0.5, 0.71], [0.0, 0.0]]
    """

    def __init__(
        self, item_features: ArrayLike | None = None, *, interactions: ArrayLike | None = None
    ) -> None:
        self.item_features = item_features
        self.interactions = interactions

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Sum the attributes of the items of each user in ``X``, or in ``interactions``."""
        if self.item_features is None:
            raise ValueError("item_features must be a table of item identifiers and attributes.")
        table = check_array(self.item_features, dtype=None, ensure_all_finite=False)
        if table.shape[1] < _MIN_TABLE_COLUMNS:
            raise ValueError(
                "item_features must have an identifier column and at least one attribute "
                f"column, got {table.shape[1]} column(s)."
            )
        self.ids_, rows = factorize(table[:, 0])
        if len(self.ids_) != len(table):
            raise ValueError("item_features holds duplicate item identifiers.")
        self.table_ = np.empty((len(table), table.shape[1] - 1), dtype=np.float64)
        self.table_[rows] = table[:, 1:].astype(np.float64)
        if not np.all(np.isfinite(self.table_)):
            raise ValueError("item_features must hold finite attributes.")

        if self.interactions is None:
            users, items, _ = check_interactions(_needs_interactions(self, X), y)
        else:
            users, items = _own_interactions(self.interactions)
        self.user_ids_, codes = _factorize(users)
        positions, known = _lookup(items, self.ids_, "item")
        self.profiles_ = np.zeros((len(self.user_ids_), self.table_.shape[1]))
        np.add.at(self.profiles_, codes[known], self.table_[positions[known]])
        self.n_interactions_ = np.bincount(codes[known], minlength=len(self.user_ids_)).astype(
            np.float64
        )
        return self

    @override
    def transform(  # pylint: disable=too-many-locals
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        del scores, context
        check_is_fitted(self)
        ids = pair_ids(pairs)
        rows, item_known = _lookup(ids[:, 1], self.ids_, "item")
        item = np.where(item_known[:, None], self.table_[rows], 0.0)
        users, user_known = _lookup(ids[:, 0], self.user_ids_, "user")
        if len(self.user_ids_):
            profile = np.where(user_known[:, None], self.profiles_[users], 0.0)
            n_interactions = np.where(user_known, self.n_interactions_[users], 0.0)
        else:
            profile, n_interactions = np.zeros_like(item), np.zeros(len(ids))

        overlap = (profile * item).sum(axis=1)
        weight = item.sum(axis=1) * n_interactions
        norm = np.linalg.norm(profile, axis=1) * np.linalg.norm(item, axis=1)
        out = np.zeros((len(ids), 2))
        np.divide(overlap, weight, out=out[:, 0], where=weight > 0)
        np.divide(overlap, norm, out=out[:, 1], where=norm > 0)
        if self.interactions is None:
            out[~user_known] = np.nan
        return out

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns."""
        del input_features
        return np.asarray(["profile_share", "profile_cosine"], dtype=object)


class TopicAffinity(FeaturesMixin, BaseEstimator):
    """How well each pair's item matches the topics of its user's history.

    Topic modeling of the interactions: every user is a document whose words are the items
    they interacted with, and latent Dirichlet allocation [1]_ explains the documents by
    ``n_topics`` topics, each a distribution over items. Where :class:`ProfileAffinity`
    needs a table of attributes, the topics are learned from the interactions alone.
    ``transform`` returns three features:

    - ``topic_probability``: the probability of the item under the user's topics,
      ``p(item | user) = sum_k p(k | user) p(item | k)``.
    - ``topic_lift``: that probability over the item's share of all interactions, which
      tells an item that suits the user from one that suits everybody.
    - ``topic_cosine``: the cosine between ``p(k | user)`` and ``p(k | item)``.

    Parameters
    ----------
    n_topics : int, default=20
        Number of topics.
    n_iter : int, default=20
        Passes of variational inference over the interactions.
    n_jobs : int, default=None
        Processes of the inference; ``None`` means 1 and ``-1`` one per core.
        The number changes the topics, even with ``random_state`` set, because each
        process draws its own starting point.
    random_state : int, RandomState instance or None, default=None
        Seeds the topics the inference starts from.

    Attributes
    ----------
    user_ids_ : ndarray of shape (n_users,)
        Sorted users seen during ``fit``.
    item_ids_ : ndarray of shape (n_items,)
        Sorted items seen during ``fit``.
    user_topics_ : ndarray of shape (n_users, n_topics)
        ``p(k | user)``; rows sum to 1.
    topic_items_ : ndarray of shape (n_topics, n_items)
        ``p(item | k)``; rows sum to 1. The largest entries of a row describe its topic.
    item_topics_ : ndarray of shape (n_items, n_topics)
        ``p(k | item)``; rows sum to 1.

    Notes
    -----
    A pair whose user or item was not seen during ``fit`` gets NaN. A repeated pair counts
    each time; the interaction values ``y`` are not used.

    The topics themselves are deliberately not features. Their order is arbitrary and
    changes with every fit, and a :class:`~skrecsys.compose.Cascade` fits its features
    twice: once to train the ranker and once more to serve. A ranker that learned from
    "topic 3" would be served another topic under that name. The three features above do
    not depend on the order.

    References
    ----------
    .. [1] D. M. Blei, A. Y. Ng and M. I. Jordan, "Latent Dirichlet Allocation", JMLR 3,
       2003.

    Examples
    --------
    >>> from skrecsys.compose import TopicAffinity
    >>> X = [["u1", "a"], ["u1", "b"], ["u2", "a"], ["u2", "b"], ["u3", "c"], ["u3", "d"]]
    >>> topics = TopicAffinity(n_topics=2, random_state=0).fit(X)
    >>> lift = topics.transform([["u1", "b"], ["u1", "c"], ["new", "c"]])[:, 1]
    >>> bool(lift[0] > 1 > lift[1])
    True
    >>> float(lift[2])
    nan
    """

    def __init__(
        self,
        n_topics: int = 20,
        *,
        n_iter: int = 20,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.n_topics = n_topics
        self.n_iter = n_iter
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Learn the topics of the interactions ``X``."""
        n_topics = check_int(self.n_topics, "n_topics", min_value=1)
        n_iter = check_int(self.n_iter, "n_iter", min_value=1)
        users, items, _ = check_interactions(_untimed(_needs_interactions(self, X)), y)
        self.user_ids_, rows = factorize(users)
        self.item_ids_, columns = factorize(items)
        counts = sp.csr_array(
            (np.ones(len(rows)), (rows, columns)),
            shape=(len(self.user_ids_), len(self.item_ids_)),
        )
        model = LatentDirichletAllocation(
            n_components=n_topics,
            max_iter=n_iter,
            learning_method="batch",
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.user_topics_ = np.asarray(model.fit_transform(counts), dtype=np.float64)
        weights = np.asarray(model.components_, dtype=np.float64)
        self.topic_items_ = weights / weights.sum(axis=1, keepdims=True)
        self.item_topics_ = (weights / weights.sum(axis=0)).T
        self.item_share_ = np.bincount(columns, minlength=len(self.item_ids_)) / len(columns)
        return self

    @override
    def transform(
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        del scores, context
        check_is_fitted(self)
        ids = pair_ids(pairs)
        users, user_known = lookup_ids(ids[:, 0], self.user_ids_, name="user")
        items, item_known = lookup_ids(ids[:, 1], self.item_ids_, name="item")
        known = np.flatnonzero(user_known & item_known)
        out = np.full((len(ids), 3), np.nan)
        for start in range(0, len(known), _PAIRS_PER_CHUNK):
            rows = known[start : start + _PAIRS_PER_CHUNK]
            user, item = users[rows], items[rows]
            user_topics, item_topics = self.user_topics_[user], self.item_topics_[item]
            probability = (user_topics * self.topic_items_[:, item].T).sum(axis=1)
            norm = np.linalg.norm(user_topics, axis=1) * np.linalg.norm(item_topics, axis=1)
            out[rows, 0] = probability
            out[rows, 1] = probability / self.item_share_[item]
            out[rows, 2] = (user_topics * item_topics).sum(axis=1) / norm
        return out

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns."""
        del input_features
        return np.asarray(["topic_probability", "topic_lift", "topic_cosine"], dtype=object)


#: The ``features`` of :class:`ConcatFeatures`: all bare components or all named ones.
FeatureList: TypeAlias = ComponentList[Features]


class ConcatFeatures(FeaturesMixin, BaseEstimator):
    """Concatenate the features of several components side by side.

    The composite of this module, as ``FeatureUnion`` is of scikit-learn's.

    Parameters
    ----------
    features : list of feature components or of (name, component) tuples
        Each is cloned and fitted as ``features_``. Unnamed components are named after
        their class in lower case, numbered when a class repeats. The names address
        nested parameters: ``name__param``.

    Attributes
    ----------
    features_ : list of (name, component) tuples
        The fitted components.

    Examples
    --------
    >>> import numpy as np
    >>> from skrecsys.compose import ConcatFeatures, GeneratorScores, JoinStaticFeatures
    >>> table = np.array([["a", 1.0], ["b", 2.0]], dtype=object)
    >>> both = ConcatFeatures([JoinStaticFeatures("item", table), GeneratorScores()]).fit()
    >>> both.transform([["u1", "b"]], scores=[0.5]).tolist()
    [[2.0, 0.5]]
    >>> both.get_params()["joinstaticfeatures__kind"]
    'item'
    """

    def __init__(self, features: FeatureList) -> None:
        self.features: FeatureList = features

    def _named(self) -> list[tuple[str, Features]]:
        """``features`` as (name, component) pairs, naming what the caller did not."""
        return name_components(self.features, "features")

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        params = dict[str, object](super().get_params(deep=False))
        if not deep:
            return params
        return params | nested_params(self._named())

    @override
    def set_params(self, **params: object) -> Self:
        if "features" in params:
            self.features = check_component_list(
                params.pop("features"), "features", is_features, _FEATURE_KIND
            )
        if not params:
            return self
        named = self._named()
        replaced = set_nested_params(type(self).__name__, named, params, is_features, _FEATURE_KIND)
        if replaced:
            explicit = isinstance(self.features[0], tuple)
            self.features = named if explicit else [component for _, component in named]
        return self

    def fit(self, X: ArrayLike | None = None, y: ArrayLike | None = None) -> Self:
        """Fit a clone of every component."""
        if not self.features:
            raise ValueError("ConcatFeatures needs at least one feature component.")
        self.features_ = []
        for name, component in self._named():
            if not is_features(component):
                raise TypeError(f"{type(component).__name__} is not a feature component.")
            self.features_.append((name, clone_as(component).fit(X, y)))
        return self

    @override
    def transform(
        self,
        pairs: ArrayLike,
        *,
        scores: ArrayLike | None = None,
        context: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        check_is_fitted(self)
        pairs = check_pairs(pairs)
        blocks = [
            component.transform(pairs, scores=scores, context=context)
            for _, component in self.features_
        ]
        return np.hstack([np.asarray(b, dtype=np.float64).reshape(len(pairs), -1) for b in blocks])

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Names of the features ``transform`` returns, prefixed with the component name."""
        del input_features
        check_is_fitted(self)
        names = []
        for name, component in self.features_:
            if not isinstance(component, FeatureNamer):
                raise TypeError(f"{name} does not name its features: no get_feature_names_out.")
            names.extend(f"{name}__{feature}" for feature in component.get_feature_names_out())
        return np.asarray(names, dtype=object)

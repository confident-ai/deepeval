from typing import List, Optional, Union, Tuple, Dict, Literal, Type
from rich.progress import (
    Progress,
)
from rich.console import Console, Theme
from pydantic import BaseModel
from itertools import chain
import datetime
import asyncio
import random
import json
from rich import print
import tqdm
import csv
import os
from contextlib import nullcontext

from deepeval.utils import get_or_create_event_loop
from deepeval.synthesizer.chunking.context_generator import ContextGenerator
from deepeval.metrics.utils import (
    is_native_model,
    trimAndLoadJson,
    initialize_model,
)
from deepeval.progress_context import synthesizer_progress_context
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseEmbeddingModel
from deepeval.dataset.golden import Golden, ConversationalGolden
from deepeval.dataset.utils import join_context
from deepeval.synthesizer.types import Evolution, PromptEvolution
from deepeval.synthesizer.templates import (
    EvolutionTemplate,
    SynthesizerTemplate,
    FilterTemplate,
    PromptEvolutionTemplate,
    PromptSynthesizerTemplate,
    ExtractionTemplate,
    ConversationalEvolutionTemplate,
    ConversationalPromptEvolutionTemplate,
)
from deepeval.synthesizer.schema import (
    SyntheticData,
    SyntheticDataList,
    ConversationalScenario,
    ConversationalScenarioList,
    ScenarioFeedback,
    RewrittenScenario,
    SQLData,
    Response,
    InputFeedback,
    RewrittenInput,
    PromptStyling,
    ConversationalPromptStyling,
)
from deepeval.synthesizer.config import (
    FiltrationConfig,
    EvolutionConfig,
    StylingConfig,
    ConversationalStylingConfig,
    ContextConstructionConfig,
)
from deepeval.synthesizer.utils import (
    print_synthesizer_status,
    SynthesizerStatus,
)
from deepeval.utils import update_pbar, add_pbar, remove_pbars

valid_file_types = ["csv", "json", "jsonl"]

evolution_map = {
    "Reasoning": EvolutionTemplate.reasoning_evolution,
    "Multi-context": EvolutionTemplate.multi_context_evolution,
    "Concretizing": EvolutionTemplate.concretizing_evolution,
    "Constrained": EvolutionTemplate.constrained_evolution,
    "Comparative": EvolutionTemplate.comparative_question_evolution,
    "Hypothetical": EvolutionTemplate.hypothetical_scenario_evolution,
    "In-Breadth": EvolutionTemplate.in_breadth_evolution,
}

conversational_evolution_map = {
    "Reasoning": ConversationalEvolutionTemplate.reasoning_evolution,
    "Multi-context": ConversationalEvolutionTemplate.multi_context_evolution,
    "Concretizing": ConversationalEvolutionTemplate.concretizing_evolution,
    "Constrained": ConversationalEvolutionTemplate.constrained_evolution,
    "Comparative": ConversationalEvolutionTemplate.comparative_question_evolution,
    "Hypothetical": ConversationalEvolutionTemplate.hypothetical_scenario_evolution,
    "In-Breadth": ConversationalEvolutionTemplate.in_breadth_evolution,
}

prompt_evolution_map = {
    "Reasoning": PromptEvolutionTemplate.reasoning_evolution,
    "Concretizing": PromptEvolutionTemplate.concretizing_evolution,
    "Constrained": PromptEvolutionTemplate.constrained_evolution,
    "Comparative": PromptEvolutionTemplate.comparative_question_evolution,
    "Hypothetical": PromptEvolutionTemplate.hypothetical_scenario_evolution,
    "In-Breadth": PromptEvolutionTemplate.in_breadth_evolution,
}

conversational_prompt_evolution_map = {
    "Reasoning": ConversationalPromptEvolutionTemplate.reasoning_evolution,
    "Concretizing": ConversationalPromptEvolutionTemplate.concretizing_evolution,
    "Constrained": ConversationalPromptEvolutionTemplate.constrained_evolution,
    "Comparative": ConversationalPromptEvolutionTemplate.comparative_question_evolution,
    "Hypothetical": ConversationalPromptEvolutionTemplate.hypothetical_scenario_evolution,
    "In-Breadth": ConversationalPromptEvolutionTemplate.in_breadth_evolution,
}

my_theme = Theme({"progress.elapsed": "cyan"})
custom_console = Console(theme=my_theme)


class ContextWithSources(BaseModel):
    context: List[str]
    source_files: List[str]
    chunk_source_files: Optional[List[str]] = None
    score: Optional[float] = None


class Synthesizer:
    def __init__(
        self,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        async_mode: bool = True,
        max_concurrent: int = 100,
        filtration_config: Optional[FiltrationConfig] = None,
        evolution_config: Optional[EvolutionConfig] = None,
        styling_config: Optional[StylingConfig] = None,
        conversational_styling_config: Optional[
            ConversationalStylingConfig
        ] = None,
        cost_tracking: bool = False,
    ):
        self.model, self.using_native_model = initialize_model(model)
        self.async_mode = async_mode
        self.max_concurrent = max_concurrent
        self.synthetic_goldens: List[Golden] = []
        self.synthetic_conversational_goldens: List[ConversationalGolden] = []
        self.filtration_config = (
            filtration_config
            if filtration_config is not None
            else FiltrationConfig(critic_model=self.model)
        )
        self.evolution_config = (
            evolution_config
            if evolution_config is not None
            else EvolutionConfig()
        )
        self.styling_config = (
            styling_config if styling_config is not None else StylingConfig()
        )
        self.conversational_styling_config = (
            conversational_styling_config
            if conversational_styling_config is not None
            else ConversationalStylingConfig()
        )
        self.set_styling_config = True if styling_config is not None else False
        self.set_conversational_styling_config = (
            True if conversational_styling_config is not None else False
        )
        self.cost_tracking = cost_tracking
        self.synthesis_cost = 0 if self.using_native_model else None

    def _build_contexts_with_sources(
        self,
        contexts: List[List[str]],
        source_files: List[str],
        context_scores: Optional[List[float]] = None,
    ) -> List[ContextWithSources]:
        contexts_with_sources: List[ContextWithSources] = []
        for idx, context in enumerate(contexts):
            source_file = source_files[idx] if idx < len(source_files) else None
            score = (
                context_scores[idx]
                if context_scores and idx < len(context_scores)
                else None
            )
            contexts_with_sources.append(
                ContextWithSources(
                    context=context,
                    source_files=[source_file] if source_file else [],
                    chunk_source_files=(
                        [source_file] * len(context) if source_file else []
                    ),
                    score=score,
                )
            )
        return contexts_with_sources

    @staticmethod
    def _validate_merge_request(
        contexts_with_sources: List[ContextWithSources],
        target_files_per_context: Optional[int],
        max_files_per_context: int,
    ) -> bool:
        """Validate merge config and report whether merging is possible.

        Returns False (skip merging, no embedding cost) when there aren't at
        least two contexts spanning two distinct source files.
        """
        if (
            target_files_per_context is not None
            and target_files_per_context < 2
        ):
            raise ValueError(
                "`target_files_per_context` must be at least 2 when provided."
            )
        if max_files_per_context < 2:
            raise ValueError("`max_files_per_context` must be at least 2.")
        if len(contexts_with_sources) < 2:
            return False
        distinct_files = {
            source
            for item in contexts_with_sources
            for source in item.source_files
        }
        return len(distinct_files) >= 2

    def _merge_cross_file_contexts(
        self,
        contexts_with_sources: List[ContextWithSources],
        embedder: DeepEvalBaseEmbeddingModel,
        target_files_per_context: Optional[int] = None,
        max_files_per_context: int = 3,
    ) -> List[ContextWithSources]:
        if not self._validate_merge_request(
            contexts_with_sources,
            target_files_per_context,
            max_files_per_context,
        ):
            return contexts_with_sources
        context_texts = [
            "\n".join(item.context) for item in contexts_with_sources
        ]
        embeddings = embedder.embed_texts(context_texts)
        return self._group_contexts_by_source(
            contexts_with_sources,
            embeddings,
            target_files_per_context,
            max_files_per_context,
        )

    async def _a_merge_cross_file_contexts(
        self,
        contexts_with_sources: List[ContextWithSources],
        embedder: DeepEvalBaseEmbeddingModel,
        target_files_per_context: Optional[int] = None,
        max_files_per_context: int = 3,
    ) -> List[ContextWithSources]:
        if not self._validate_merge_request(
            contexts_with_sources,
            target_files_per_context,
            max_files_per_context,
        ):
            return contexts_with_sources
        context_texts = [
            "\n".join(item.context) for item in contexts_with_sources
        ]
        embeddings = await embedder.a_embed_texts(context_texts)
        return self._group_contexts_by_source(
            contexts_with_sources,
            embeddings,
            target_files_per_context,
            max_files_per_context,
        )

    def _group_contexts_by_source(
        self,
        contexts_with_sources: List[ContextWithSources],
        embeddings: List[List[float]],
        target_files_per_context: Optional[int],
        max_files_per_context: int,
    ) -> List[ContextWithSources]:
        """Partition contexts into disjoint-source groups by similarity.

        Each context is consumed by at most one group, so the total number of
        contexts never grows and content is never duplicated across goldens.
        """
        max_available_files = len(
            {
                source
                for item in contexts_with_sources
                for source in item.source_files
            }
        )

        consumed: set = set()
        merged_contexts: List[ContextWithSources] = []
        underfilled = 0

        for idx, current in enumerate(contexts_with_sources):
            if idx in consumed:
                continue
            consumed.add(idx)

            if not current.source_files:
                merged_contexts.append(current)
                continue

            if target_files_per_context is None:
                # Cap the auto-target so we never merge every distinct file,
                # which would blow up context size and token cost.
                upper = min(max_available_files, max_files_per_context)
                target_count = random.randint(2, upper) if upper >= 2 else 1
            else:
                target_count = min(
                    target_files_per_context,
                    max_available_files,
                    max_files_per_context,
                )

            merged_sources = set(current.source_files)

            # Rank unconsumed, disjoint-source candidates by similarity.
            candidate_scores: List[Tuple[int, float]] = []
            for candidate_idx, candidate in enumerate(contexts_with_sources):
                if candidate_idx in consumed:
                    continue
                # Skip unlabeled candidates: an empty source set never
                # intersects, so it would otherwise be wrongly eligible.
                if not candidate.source_files:
                    continue
                if merged_sources & set(candidate.source_files):
                    continue
                candidate_scores.append(
                    (
                        candidate_idx,
                        self._cosine_similarity(
                            embeddings[idx], embeddings[candidate_idx]
                        ),
                    )
                )
            # Shuffle first so equally-similar candidates break ties randomly.
            random.shuffle(candidate_scores)
            candidate_scores.sort(key=lambda pair: pair[1], reverse=True)

            chosen_indices: List[int] = []
            for candidate_idx, _ in candidate_scores:
                candidate_sources = set(
                    contexts_with_sources[candidate_idx].source_files
                )
                if merged_sources & candidate_sources:
                    continue
                chosen_indices.append(candidate_idx)
                merged_sources.update(candidate_sources)
                if len(merged_sources) >= target_count:
                    break

            # Track groups that couldn't reach the achievable target (too few
            # disjoint-source partners available) so we can warn the user.
            if (
                target_files_per_context is not None
                and len(merged_sources) < target_count
            ):
                underfilled += 1

            if not chosen_indices:
                merged_contexts.append(current)
                continue

            merged_context = list(current.context)
            merged_source_files = list(current.source_files)
            merged_chunk_source_files = list(current.chunk_source_files or [])
            for chosen_idx in chosen_indices:
                consumed.add(chosen_idx)
                partner = contexts_with_sources[chosen_idx]
                merged_context.extend(partner.context)
                merged_source_files.extend(partner.source_files)
                merged_chunk_source_files.extend(
                    partner.chunk_source_files or []
                )

            merged_contexts.append(
                ContextWithSources(
                    context=merged_context,
                    source_files=list(dict.fromkeys(merged_source_files)),
                    chunk_source_files=merged_chunk_source_files,
                    score=current.score,
                )
            )

        if underfilled:
            print_synthesizer_status(
                SynthesizerStatus.WARNING,
                "Cross-file context merging",
                f"{underfilled} context(s) could not reach the requested "
                f"`target_files_per_context`={target_files_per_context} due to "
                f"too few distinct source files; generated with fewer files.",
            )

        return merged_contexts

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _format_context_with_sources(
        context: List[str],
        chunk_source_files: Optional[List[str]],
    ) -> List[str]:
        # Only label chunks when the context genuinely spans >1 source file.
        # Single-file contexts are left untouched so the default (non
        # cross-file) generation path is unchanged.
        if (
            not chunk_source_files
            or len(chunk_source_files) != len(context)
            or len(set(chunk_source_files)) < 2
        ):
            return context
        return [
            f"[SOURCE: {source}] {chunk}"
            for source, chunk in zip(chunk_source_files, context)
        ]

    #############################################################
    # Generate Goldens from Docs
    #############################################################

    def generate_goldens_from_docs(
        self,
        document_paths: List[str],
        include_expected_output: bool = True,
        max_goldens_per_context: int = 2,
        context_construction_config: Optional[ContextConstructionConfig] = None,
        expected_output_schema: Optional[Type[BaseModel]] = None,
        _send_data=True,
    ) -> List[Golden]:
        self.synthetic_goldens = []
        self.synthesis_cost = 0 if self.using_native_model else None
        if context_construction_config is None:
            context_construction_config = ContextConstructionConfig(
                critic_model=self.model
            )
        if context_construction_config.critic_model is None:
            context_construction_config.critic_model = self.model

        if self.async_mode:
            loop = get_or_create_event_loop()
            goldens = loop.run_until_complete(
                self.a_generate_goldens_from_docs(
                    document_paths=document_paths,
                    include_expected_output=include_expected_output,
                    max_goldens_per_context=max_goldens_per_context,
                    context_construction_config=context_construction_config,
                    _reset_cost=False,
                )
            )
        else:
            context_generator = ContextGenerator(
                document_paths=document_paths,
                encoding=context_construction_config.encoding,
                embedder=context_construction_config.embedder,
                chunk_size=context_construction_config.chunk_size,
                chunk_overlap=context_construction_config.chunk_overlap,
                model=context_construction_config.critic_model,
                filter_threshold=context_construction_config.context_quality_threshold,
                similarity_threshold=context_construction_config.context_similarity_threshold,
                max_retries=context_construction_config.max_retries,
            )
            num_contexts = (
                context_construction_config.max_contexts_per_document
                * len(document_paths)
            )
            total_goldens = num_contexts * max_goldens_per_context

            with synthesizer_progress_context(
                method="docs",
                evaluation_model=self.model.get_model_name(),
                num_evolutions=self.evolution_config.num_evolutions,
                evolutions=self.evolution_config.evolutions,
                embedder=context_construction_config.embedder.get_model_name(),
                max_generations=total_goldens,
                pbar_total=3 + num_contexts,
            ) as (progress, pbar_id), progress:

                # Generate contexts
                contexts, source_files, context_scores = (
                    context_generator.generate_contexts(
                        max_contexts_per_source_file=context_construction_config.max_contexts_per_document,
                        min_contexts_per_source_file=context_construction_config.min_contexts_per_document,
                        max_context_size=context_construction_config.max_context_length,
                        min_context_size=context_construction_config.min_context_length,
                        progress=progress,
                        pbar_id=pbar_id,
                    )
                )
                if self.synthesis_cost:
                    self.synthesis_cost += context_generator.total_cost
                print_synthesizer_status(
                    SynthesizerStatus.SUCCESS,
                    "Context Construction",
                    f"Utilizing {len(set(chain.from_iterable(contexts)))} out of {context_generator.total_chunks} chunks.",
                )
                advance = max(num_contexts - len(contexts), 0)
                (
                    update_pbar(progress, pbar_id, advance) if advance else None
                )  # prevent pbar removal error if advance is 0

                contexts_with_sources = self._build_contexts_with_sources(
                    contexts=contexts,
                    source_files=source_files,
                    context_scores=context_scores,
                )
                if context_construction_config.allow_cross_file_contexts:
                    contexts_with_sources = self._merge_cross_file_contexts(
                        contexts_with_sources,
                        context_construction_config.embedder,
                        context_construction_config.target_files_per_context,
                        context_construction_config.max_files_per_context,
                    )

                # Generate goldens from contexts
                goldens = self.generate_goldens_from_contexts(
                    contexts=[item.context for item in contexts_with_sources],
                    include_expected_output=include_expected_output,
                    max_goldens_per_context=max_goldens_per_context,
                    source_files=[
                        item.source_files for item in contexts_with_sources
                    ],
                    context_chunk_source_files=[
                        item.chunk_source_files or []
                        for item in contexts_with_sources
                    ],
                    target_files_per_context=context_construction_config.target_files_per_context,
                    expected_output_schema=expected_output_schema,
                    _context_scores=[
                        item.score if item.score is not None else 0.0
                        for item in contexts_with_sources
                    ],
                    _progress=progress,
                    _pbar_id=pbar_id,
                    _send_data=False,
                    _reset_cost=False,
                )
                if self.cost_tracking and self.using_native_model:
                    print(f"💰 API cost: {self.synthesis_cost:.6f}")
                if _send_data:
                    pass
                remove_pbars(
                    progress,
                    [
                        context_generator.pbar_generate_contexts_id,
                        context_generator.pbar_chunk_docs_id,
                        context_generator.pbar_load_docs_id,
                        pbar_id,
                    ],
                )

        return goldens

    async def a_generate_goldens_from_docs(
        self,
        document_paths: List[str],
        include_expected_output: bool = True,
        max_goldens_per_context: int = 2,
        context_construction_config: Optional[ContextConstructionConfig] = None,
        _reset_cost=True,
        expected_output_schema: Optional[Type[BaseModel]] = None,
    ):
        if context_construction_config is None:
            context_construction_config = ContextConstructionConfig(
                critic_model=self.model
            )
        if context_construction_config.critic_model is None:
            context_construction_config.critic_model = self.model
        if _reset_cost:
            self.synthesis_cost = 0 if self.using_native_model else None
            self.synthetic_goldens = []

        context_generator = ContextGenerator(
            document_paths=document_paths,
            encoding=context_construction_config.encoding,
            embedder=context_construction_config.embedder,
            chunk_size=context_construction_config.chunk_size,
            chunk_overlap=context_construction_config.chunk_overlap,
            model=context_construction_config.critic_model,
            filter_threshold=context_construction_config.context_quality_threshold,
            similarity_threshold=context_construction_config.context_similarity_threshold,
            max_retries=context_construction_config.max_retries,
        )
        num_contexts = (
            context_construction_config.max_contexts_per_document
            * len(document_paths)
        )
        total_goldens = num_contexts * max_goldens_per_context

        with synthesizer_progress_context(
            method="docs",
            evaluation_model=self.model.get_model_name(),
            num_evolutions=self.evolution_config.num_evolutions,
            evolutions=self.evolution_config.evolutions,
            embedder=context_construction_config.embedder.get_model_name(),
            max_generations=total_goldens,
            pbar_total=3 + num_contexts,
        ) as (progress, pbar_id), progress:

            # Generate contexts
            contexts, source_files, context_scores = (
                await context_generator.a_generate_contexts(
                    max_contexts_per_source_file=context_construction_config.max_contexts_per_document,
                    min_contexts_per_source_file=context_construction_config.min_contexts_per_document,
                    max_context_size=context_construction_config.max_context_length,
                    min_context_size=context_construction_config.min_context_length,
                    progress=progress,
                    pbar_id=pbar_id,
                )
            )
            if self.synthesis_cost:
                self.synthesis_cost += context_generator.total_cost
            print_synthesizer_status(
                SynthesizerStatus.SUCCESS,
                "Context Construction",
                f"Utilizing {len(set(chain.from_iterable(contexts)))} out of {context_generator.total_chunks} chunks.",
            )
            advance = max(num_contexts - len(contexts), 0)
            (
                update_pbar(progress, pbar_id, advance) if advance else None
            )  # prevent pbar removal error if advance is 0

            contexts_with_sources = self._build_contexts_with_sources(
                contexts=contexts,
                source_files=source_files,
                context_scores=context_scores,
            )
            if context_construction_config.allow_cross_file_contexts:
                contexts_with_sources = await self._a_merge_cross_file_contexts(
                    contexts_with_sources,
                    context_construction_config.embedder,
                    context_construction_config.target_files_per_context,
                    context_construction_config.max_files_per_context,
                )

            # Generate goldens from contexts
            goldens = await self.a_generate_goldens_from_contexts(
                contexts=[item.context for item in contexts_with_sources],
                include_expected_output=include_expected_output,
                max_goldens_per_context=max_goldens_per_context,
                source_files=[
                    item.source_files for item in contexts_with_sources
                ],
                context_chunk_source_files=[
                    item.chunk_source_files or []
                    for item in contexts_with_sources
                ],
                target_files_per_context=context_construction_config.target_files_per_context,
                expected_output_schema=expected_output_schema,
                _context_scores=[
                    item.score if item.score is not None else 0.0
                    for item in contexts_with_sources
                ],
                _progress=progress,
                _pbar_id=pbar_id,
                _reset_cost=False,
            )
            if _reset_cost and self.cost_tracking and self.using_native_model:
                print(f"💰 API cost: {self.synthesis_cost:.6f}")
            remove_pbars(
                progress,
                [
                    context_generator.pbar_generate_contexts_id,
                    context_generator.pbar_chunk_docs_id,
                    context_generator.pbar_load_docs_id,
                    pbar_id,
                ],
            )
            self.synthetic_goldens.extend(goldens)
            return goldens

    #############################################################
    # Generate Goldens from Contexts
    #############################################################

    def generate_goldens_from_contexts(
        self,
        contexts: List[List[str]],
        include_expected_output: bool = True,
        max_goldens_per_context: int = 2,
        source_files: Optional[List[Union[str, List[str]]]] = None,
        context_chunk_source_files: Optional[List[List[str]]] = None,
        target_files_per_context: Optional[int] = None,
        expected_output_schema: Optional[Type[BaseModel]] = None,
        _context_scores: Optional[List[float]] = None,
        _progress: Optional[Progress] = None,
        _pbar_id: Optional[int] = None,
        _send_data: bool = True,
        _reset_cost: bool = True,
    ) -> List[Golden]:
        if _reset_cost:
            self.synthetic_goldens = []
            self.synthesis_cost = 0 if self.using_native_model else None
        goldens: List[Golden] = []

        if self.async_mode:
            loop = get_or_create_event_loop()
            goldens.extend(
                loop.run_until_complete(
                    self.a_generate_goldens_from_contexts(
                        contexts=contexts,
                        include_expected_output=include_expected_output,
                        max_goldens_per_context=max_goldens_per_context,
                        source_files=source_files,
                        context_chunk_source_files=context_chunk_source_files,
                        target_files_per_context=target_files_per_context,
                        expected_output_schema=expected_output_schema,
                    )
                )
            )
        else:
            with synthesizer_progress_context(
                method="default",
                num_evolutions=self.evolution_config.num_evolutions,
                evolutions=self.evolution_config.evolutions,
                evaluation_model=self.model.get_model_name(),
                embedder=None,
                max_generations=len(contexts) * max_goldens_per_context,
                async_mode=False,
                progress=_progress,
                pbar_id=_pbar_id,
                pbar_total=len(contexts),
            ) as (progress, pbar_id), (
                progress if _progress is None else nullcontext()
            ):

                for context_index, context in enumerate(contexts):
                    formatted_context = self._format_context_with_sources(
                        context=context,
                        chunk_source_files=(
                            context_chunk_source_files[context_index]
                            if context_chunk_source_files is not None
                            and context_index < len(context_chunk_source_files)
                            else None
                        ),
                    )
                    # Calculate pbar lengths
                    should_style = (
                        self.styling_config.input_format
                        or self.styling_config.scenario
                        or self.styling_config.task
                    )
                    pbar_len_style = 1 if should_style else 0
                    pbar_len_expected_output = (
                        1 if include_expected_output else 0
                    )
                    pbar_len_evolve = (
                        self.evolution_config.num_evolutions
                        + pbar_len_style
                        + pbar_len_expected_output
                    )

                    # Add pbars
                    pbar_generate_goldens_id = add_pbar(
                        progress,
                        f"\t⚡ Generating goldens from context #{context_index}",
                        total=1 + max_goldens_per_context,
                    )
                    pbar_generate_inputs_id = add_pbar(
                        progress,
                        f"\t\t💡 Generating {max_goldens_per_context} input(s)",
                        total=2,
                    )
                    pbar_evolve_input_ids = []
                    for i in range(max_goldens_per_context):
                        pbar_evolve_input_ids.append(
                            add_pbar(
                                progress,
                                f"\t\t🧬 Evolving input #{i}",
                                total=pbar_len_evolve,
                            )
                        )

                    # Generate inputs
                    prompt = SynthesizerTemplate.generate_synthetic_inputs(
                        context=formatted_context,
                        max_goldens_per_context=max_goldens_per_context,
                        scenario=self.styling_config.scenario,
                        task=self.styling_config.task,
                        input_format=self.styling_config.input_format,
                        available_source_files=(
                            source_files[context_index]
                            if source_files is not None
                            and context_index < len(source_files)
                            and isinstance(source_files[context_index], list)
                            else None
                        ),
                        target_files_per_context=target_files_per_context,
                    )
                    synthetic_inputs = self._generate_inputs(prompt)
                    update_pbar(progress, pbar_generate_inputs_id, remove=False)

                    # Qualify inputs
                    qualified_synthetic_inputs: List[SyntheticData]
                    scores: List[float]
                    qualified_synthetic_inputs, scores = self._rewrite_inputs(
                        formatted_context, synthetic_inputs
                    )
                    update_pbar(progress, pbar_generate_inputs_id, remove=False)
                    update_pbar(
                        progress, pbar_generate_goldens_id, remove=False
                    )

                    for input_index, data in enumerate(
                        qualified_synthetic_inputs
                    ):
                        context_source_files: List[str] = []
                        if source_files is not None and context_index < len(
                            source_files
                        ):
                            context_source = source_files[context_index]
                            if isinstance(context_source, list):
                                context_source_files = context_source
                            elif context_source:
                                context_source_files = [context_source]

                        # Evolve input
                        evolved_input, evolutions_used = self._evolve_input(
                            input=data.input,
                            context=formatted_context,
                            num_evolutions=self.evolution_config.num_evolutions,
                            evolutions=self.evolution_config.evolutions,
                            progress=progress,
                            pbar_evolve_input_id=pbar_evolve_input_ids[
                                input_index
                            ],
                            remove_pbar=False,
                        )

                        if should_style:
                            prompt = SynthesizerTemplate.rewrite_evolved_input(
                                input_format=self.styling_config.input_format,
                                evolved_input=evolved_input,
                                scenario=self.styling_config.scenario,
                                task=self.styling_config.task,
                            )
                            update_pbar(
                                progress,
                                pbar_evolve_input_ids[input_index],
                                remove=False,
                            )
                            res: SyntheticData = self._generate_schema(
                                prompt,
                                SyntheticData,
                                self.model,
                            )
                            evolved_input = res.input

                        # Synthesize Golden
                        golden = Golden(
                            input=evolved_input,
                            context=context,
                            source_file=(
                                context_source_files[0]
                                if context_source_files
                                else None
                            ),
                            additional_metadata={
                                "evolutions": evolutions_used,
                                "synthetic_input_quality": scores[input_index],
                                "context_source_files": context_source_files,
                                "used_source_files": (
                                    data.used_source_files or []
                                ),
                                "context_quality": (
                                    _context_scores[context_index]
                                    if _context_scores is not None
                                    else None
                                ),
                            },
                        )

                        # Generated expected output
                        if include_expected_output:
                            prompt = SynthesizerTemplate.generate_synthetic_expected_output(
                                input=golden.input,
                                context="\n".join(golden.context),
                                expected_output_format=self.styling_config.expected_output_format,
                            )
                            if expected_output_schema is not None:
                                res = self._generate_schema(
                                    prompt, expected_output_schema, self.model
                                ).model_dump_json()
                            else:
                                res = self._generate(prompt)
                            golden.expected_output = res
                            update_pbar(
                                progress,
                                pbar_evolve_input_ids[input_index],
                                remove=False,
                            )

                        goldens.append(golden)
                        update_pbar(
                            progress, pbar_generate_goldens_id, remove=False
                        )

                    # Add remaining progress if not enough goldens generated
                    update_pbar(progress, pbar_id, remove=False)
                    remove_pbars(
                        progress,
                        pbar_evolve_input_ids
                        + [pbar_generate_inputs_id, pbar_generate_goldens_id],
                    )

                # Remove pbar if not from docs
                remove_pbars(progress, [pbar_id]) if _progress is None else None

        if _send_data:
            pass
        if _reset_cost and self.cost_tracking and self.using_native_model:
            print(f"💰 API cost: {self.synthesis_cost:.6f}")
        self.synthetic_goldens.extend(goldens)
        return goldens

    async def a_generate_goldens_from_contexts(
        self,
        contexts: List[List[str]],
        include_expected_output: bool = True,
        max_goldens_per_context: int = 2,
        source_files: Optional[List[Union[str, List[str]]]] = None,
        context_chunk_source_files: Optional[List[List[str]]] = None,
        target_files_per_context: Optional[int] = None,
        expected_output_schema: Optional[Type[BaseModel]] = None,
        _context_scores: Optional[List[float]] = None,
        _progress: Optional[Progress] = None,
        _pbar_id: Optional[int] = None,
        _reset_cost: bool = True,
    ) -> List[Golden]:
        if _reset_cost:
            self.synthetic_goldens = []
            self.synthesis_cost = 0 if self.using_native_model else None
        context_semaphore = asyncio.Semaphore(self.max_concurrent)
        worker_semaphore = asyncio.Semaphore(self.max_concurrent)
        goldens: List[Golden] = []

        with synthesizer_progress_context(
            method="default",
            num_evolutions=self.evolution_config.num_evolutions,
            evolutions=self.evolution_config.evolutions,
            evaluation_model=self.model.get_model_name(),
            embedder=None,
            max_generations=len(contexts) * max_goldens_per_context,
            async_mode=True,
            pbar_id=_pbar_id,
            pbar_total=len(contexts),
            progress=_progress,
        ) as (progress, pbar_id), (
            progress if _progress is None else nullcontext()
        ):
            tasks = [
                self.task_wrapper(
                    context_semaphore,
                    self._a_generate_from_context,
                    semaphore=worker_semaphore,
                    context=context,
                    goldens=goldens,
                    include_expected_output=include_expected_output,
                    max_goldens_per_context=max_goldens_per_context,
                    source_files=source_files,
                    context_chunk_source_files=context_chunk_source_files,
                    target_files_per_context=target_files_per_context,
                    expected_output_schema=expected_output_schema,
                    context_index=index,
                    progress=progress,
                    pbar_id=pbar_id,
                    context_scores=_context_scores,
                )
                for index, context in enumerate(contexts)
            ]
            await asyncio.gather(*tasks)
            remove_pbars(progress, [pbar_id]) if _progress is None else None

        if _reset_cost and self.cost_tracking and self.using_native_model:
            print(f"💰 API cost: {self.synthesis_cost:.6f}")
        return goldens

    async def _a_generate_from_context(
        self,
        semaphore: asyncio.Semaphore,
        context: List[str],
        goldens: List[Golden],
        include_expected_output: bool,
        max_goldens_per_context: int,
        source_files: Optional[List[Union[str, List[str]]]],
        context_chunk_source_files: Optional[List[List[str]]],
        target_files_per_context: Optional[int],
        context_index: int,
        expected_output_schema: Optional[Type[BaseModel]] = None,
        progress: Optional[Progress] = None,
        pbar_id: Optional[int] = None,
        context_scores: Optional[List[float]] = None,
    ):
        # Calculate pbar lengths
        should_style = (
            self.styling_config.input_format
            or self.styling_config.scenario
            or self.styling_config.task
        )
        pbar_len_style = 1 if should_style else 0
        pbar_len_expected_output = 1 if include_expected_output else 0
        pbar_len_evolve = (
            self.evolution_config.num_evolutions
            + pbar_len_style
            + pbar_len_expected_output
        )

        # Add pbars
        pbar_generate_goldens_id = add_pbar(
            progress,
            f"\t⚡ Generating goldens from context #{context_index}",
            total=1 + max_goldens_per_context,
        )
        pbar_generate_inputs_id = add_pbar(
            progress,
            f"\t\t💡 Generating {max_goldens_per_context} input(s)",
            total=2,
        )
        pbar_evolve_input_ids = []
        for i in range(max_goldens_per_context):
            pbar_evolve_input_ids.append(
                add_pbar(
                    progress,
                    f"\t\t🧬 Evolving input #{i}",
                    total=pbar_len_evolve,
                )
            )

        # Generate inputs
        formatted_context = self._format_context_with_sources(
            context=context,
            chunk_source_files=(
                context_chunk_source_files[context_index]
                if context_chunk_source_files is not None
                and context_index < len(context_chunk_source_files)
                else None
            ),
        )
        prompt = SynthesizerTemplate.generate_synthetic_inputs(
            context=formatted_context,
            max_goldens_per_context=max_goldens_per_context,
            scenario=self.styling_config.scenario,
            task=self.styling_config.task,
            input_format=self.styling_config.input_format,
            available_source_files=(
                source_files[context_index]
                if source_files is not None
                and context_index < len(source_files)
                and isinstance(source_files[context_index], list)
                else None
            ),
            target_files_per_context=target_files_per_context,
        )
        synthetic_inputs: List[SyntheticData] = await self._a_generate_inputs(
            prompt
        )
        # Limit the length of the synthetic inputs to the maximum allowed
        synthetic_inputs = synthetic_inputs[:max_goldens_per_context]
        update_pbar(progress, pbar_generate_inputs_id, remove=False)

        # Qualify inputs
        qualified_synthetic_inputs: List[SyntheticData]
        scores: List[float]
        qualified_synthetic_inputs, scores = await self._a_rewrite_inputs(
            formatted_context, synthetic_inputs
        )
        update_pbar(progress, pbar_generate_inputs_id, remove=False)
        update_pbar(progress, pbar_generate_goldens_id, remove=False)

        # Helper function to process each input in parallel
        async def process_input(
            input_index: int,
            data: SyntheticData,
            progress: Optional[Progress] = None,
        ):
            context_source_files: List[str] = []
            if source_files is not None and context_index < len(source_files):
                context_source = source_files[context_index]
                if isinstance(context_source, list):
                    context_source_files = context_source
                elif context_source:
                    context_source_files = [context_source]

            # Evolve input
            evolved_input, evolutions_used = await self._a_evolve_input(
                input=data.input,
                context=formatted_context,
                num_evolutions=self.evolution_config.num_evolutions,
                evolutions=self.evolution_config.evolutions,
                progress=progress,
                pbar_evolve_input_id=pbar_evolve_input_ids[input_index],
                remove_pbar=False,
            )

            if should_style:
                prompt = SynthesizerTemplate.rewrite_evolved_input(
                    input_format=self.styling_config.input_format,
                    evolved_input=evolved_input,
                    scenario=self.styling_config.scenario,
                    task=self.styling_config.task,
                )
                res: SyntheticData = await self._a_generate_schema(
                    prompt,
                    SyntheticData,
                    self.model,
                )
                evolved_input = res.input
                update_pbar(
                    progress, pbar_evolve_input_ids[input_index], remove=False
                )

            # Generate expected output
            expected_output = None
            if include_expected_output:
                expected_output_prompt = SynthesizerTemplate.generate_synthetic_expected_output(
                    input=evolved_input,
                    context="\n".join(context),
                    expected_output_format=self.styling_config.expected_output_format,
                )
                if expected_output_schema is not None:
                    structured = await self._a_generate_schema(
                        expected_output_prompt,
                        expected_output_schema,
                        self.model,
                    )
                    expected_output = structured.model_dump_json()
                else:
                    expected_output = await self._a_generate(
                        expected_output_prompt
                    )
                update_pbar(
                    progress, pbar_evolve_input_ids[input_index], remove=False
                )

            # Create Golden
            golden = Golden(
                input=evolved_input,
                context=context,
                expected_output=expected_output,
                source_file=(
                    context_source_files[0] if context_source_files else None
                ),
                additional_metadata={
                    "evolutions": evolutions_used,
                    "synthetic_input_quality": scores[input_index],
                    "context_source_files": context_source_files,
                    "used_source_files": (data.used_source_files or []),
                    # "context_quality": (
                    #     context_scores[data_index]
                    #     if context_scores is not None
                    #     else None
                    # ),
                },
            )
            update_pbar(progress, pbar_generate_goldens_id, remove=False)
            return golden

        # Process all inputs in parallel using asyncio.gather
        tasks = [
            self.task_wrapper(semaphore, process_input, index, data, progress)
            for index, data in enumerate(qualified_synthetic_inputs)
        ]
        results = await asyncio.gather(*tasks)

        # Add remaining progress if not enough goldens generated
        update_pbar(progress, pbar_id, remove=False)
        remove_pbars(
            progress,
            pbar_evolve_input_ids
            + [pbar_generate_inputs_id, pbar_generate_goldens_id],
        )
        goldens.extend(results)

    async def _a_generate_text_to_sql_from_context(
        self,
        context: List[str],
        goldens: List[Golden],
        include_expected_output: bool,
        max_goldens_per_context: int,
        progress_bar: tqdm.std.tqdm,
    ):
        # Generate inputs
        prompt = SynthesizerTemplate.generate_text2sql_inputs(
            context=context, max_goldens_per_context=max_goldens_per_context
        )
        synthetic_inputs: List[SyntheticData] = await self._a_generate_inputs(
            prompt
        )
        for data in synthetic_inputs:
            # Generate expected output
            expected_output = None
            if include_expected_output:
                prompt = SynthesizerTemplate.generate_text2sql_expected_output(
                    input=data.input, context="\n".join(context)
                )
                expected_output: SQLData = await self._a_generate_schema(
                    prompt, SQLData, self.model
                )

            # Synthesize Golden
            golden = Golden(
                input=data.input,
                context=context,
                expected_output=(
                    expected_output.sql if expected_output is not None else None
                ),
            )
            goldens.append(golden)

            # Update progress bar
            if progress_bar is not None:
                progress_bar.update(1)

    #############################################################
    # Generate Goldens from Scratch
    #############################################################

    async def a_generate_goldens_from_scratch(
        self,
        num_goldens: int,
    ) -> List[Golden]:
        if (
            self.styling_config.scenario is None
            or self.styling_config.task is None
            or self.styling_config.input_format is None
        ):
            raise TypeError(
                "`scenario`, `task`, and `input_format` in `styling_config` must not be None when generation goldens from scratch."
            )
        self.synthetic_goldens = []
        self.synthesis_cost = 0 if self.using_native_model else None
        semaphore = asyncio.Semaphore(self.max_concurrent)

        transformed_evolutions = self.transform_distribution(
            self.evolution_config.evolutions
        )
        goldens: List[Golden] = []

        with synthesizer_progress_context(
            method="Scratch",
            num_evolutions=self.evolution_config.num_evolutions,
            evolutions=transformed_evolutions,
            evaluation_model=self.model.get_model_name(),
            embedder=None,
            max_generations=num_goldens,
            async_mode=True,
            pbar_total=num_goldens + 1,
        ) as (progress, pbar_id), progress:
            # Generate inputs
            prompt = PromptSynthesizerTemplate.generate_synthetic_prompts(
                scenario=self.styling_config.scenario,
                task=self.styling_config.task,
                input_format=self.styling_config.input_format,
                num_goldens=num_goldens,
            )
            synthetic_data = self._generate_inputs(prompt)
            update_pbar(progress, pbar_id)

            # Evolve inputs
            async def evolve_input(i, data: SyntheticData):
                pbar_evolve_input_id = add_pbar(
                    progress,
                    f"      🧬 Evolving inputs (#{i})",
                    total=self.evolution_config.num_evolutions,
                )
                evolved_prompts = await self.task_wrapper(
                    semaphore,
                    self._a_evolve_input,
                    input=data.input,
                    num_evolutions=self.evolution_config.num_evolutions,
                    evolutions=transformed_evolutions,
                    progress=progress,
                    pbar_evolve_input_id=pbar_evolve_input_id,
                )
                update_pbar(progress, pbar_id)
                return evolved_prompts

            tasks = [
                evolve_input(i, data) for i, data in enumerate(synthetic_data)
            ]
            evolved_prompts_list = await asyncio.gather(*tasks)

            # Synthesize Goldens
            goldens = [
                Golden(
                    input=evolved_prompt,
                    additional_metadata={"evolutions": evolutions},
                )
                for evolved_prompt, evolutions in evolved_prompts_list
            ]

        self.synthetic_goldens.extend(goldens)
        return goldens

    def generate_goldens_from_scratch(
        self,
        num_goldens: int,
        _send_data: bool = True,
    ) -> List[Golden]:
        if (
            self.styling_config.scenario is None
            or self.styling_config.task is None
            or self.styling_config.input_format is None
        ):
            raise TypeError(
                "`scenario`, `task`, and `input_format` in `styling_config` must not be None when generation goldens from scratch."
            )
        self.synthetic_goldens = []
        self.synthesis_cost = 0 if self.using_native_model else None

        transformed_evolutions = self.transform_distribution(
            self.evolution_config.evolutions
        )
        goldens: List[Golden] = []
        if self.async_mode:
            loop = get_or_create_event_loop()
            goldens.extend(
                loop.run_until_complete(
                    self.a_generate_goldens_from_scratch(
                        num_goldens=num_goldens,
                    )
                )
            )
        else:
            with synthesizer_progress_context(
                method="Scratch",
                num_evolutions=self.evolution_config.num_evolutions,
                evolutions=transformed_evolutions,
                evaluation_model=self.model.get_model_name(),
                embedder=None,
                max_generations=num_goldens,
                async_mode=False,
                pbar_total=num_goldens + 1,
            ) as (progress, pbar_id), progress:

                # Generate inputs
                prompt = PromptSynthesizerTemplate.generate_synthetic_prompts(
                    scenario=self.styling_config.scenario,
                    task=self.styling_config.task,
                    input_format=self.styling_config.input_format,
                    num_goldens=num_goldens,
                )
                synthetic_data = self._generate_inputs(prompt)
                update_pbar(progress, pbar_id)

                # Evolve inputs
                evolved_prompts = []
                for i, data in enumerate(synthetic_data):
                    pbar_evolve_input_id = add_pbar(
                        progress,
                        f"      🧬 Evolving inputs (#{i})",
                        total=self.evolution_config.num_evolutions,
                    )
                    evolved_prompt, evolutions_used = self._evolve_input(
                        input=data.input,
                        num_evolutions=self.evolution_config.num_evolutions,
                        evolutions=transformed_evolutions,
                        progress=progress,
                        pbar_evolve_input_id=pbar_evolve_input_id,
                    )
                    evolved_prompts.append((evolved_prompt, evolutions_used))
                    update_pbar(progress, pbar_id)

                # Synthesize Goldens
                for evolved_prompt, evolutions in evolved_prompts:
                    golden = Golden(
                        input=evolved_prompt,
                        additional_metadata={"evolutions": evolutions},
                    )
                    goldens.append(golden)

        # Wrap up Synthesis
        self.synthetic_goldens.extend(goldens)
        if _send_data:
            pass
        return goldens

    def transform_distribution(
        self, evolutions: Dict[Evolution, float]
    ) -> Dict[PromptEvolution, float]:
        prompt_evolutions: Dict[PromptEvolution, float] = {}
        for evo, weight in evolutions.items():
            if evo == Evolution.MULTICONTEXT:
                continue
            prompt_evolution = self.map_evolution_to_prompt_evolution(evo)
            prompt_evolutions[prompt_evolution] = weight
        return prompt_evolutions

    def map_evolution_to_prompt_evolution(
        self, evolution: Evolution
    ) -> PromptEvolution:
        try:
            return PromptEvolution[evolution.name]
        except KeyError:
            raise KeyError(
                f"Evolution '{evolution.name}' not available for this method."
            )

    #############################################################
    # Generate from goldens
    #############################################################

    def generate_goldens_from_goldens(
        self,
        goldens: List[Golden],
        max_goldens_per_golden: int = 2,
        include_expected_output: bool = True,
    ) -> List[Golden]:
        self.synthetic_goldens = []
        if self.async_mode:
            loop = get_or_create_event_loop()
            result = loop.run_until_complete(
                self.a_generate_goldens_from_goldens(
                    goldens=goldens,
                    max_goldens_per_golden=max_goldens_per_golden,
                    include_expected_output=include_expected_output,
                )
            )
            self.synthetic_goldens.extend(result)
            return result
        else:
            # Extract contexts and source files from goldens
            contexts = []
            source_files = []
            for golden in goldens:
                if golden.context is None:
                    continue
                contexts.append(golden.context)
                source_files.append(golden.source_file)

            # Extract styles from goldens if not already set
            if not self.set_styling_config:
                example_inputs = random.sample(
                    [golden.input for golden in goldens], min(len(goldens), 10)
                )
                styling_prompt = (
                    ExtractionTemplate.extract_prompt_structure_from_inputs(
                        example_inputs
                    )
                )
                styles = self._generate_schema(
                    styling_prompt, PromptStyling, self.model
                )
                styles_json = json.loads(styles.model_dump_json())
                styling_config = StylingConfig(
                    **styles_json, expected_output_format=None
                )
                self.styling_config = styling_config
            # Generate goldens from scratch or from contexts if available
            if len(contexts) == 0:
                return self.generate_goldens_from_scratch(
                    num_goldens=len(goldens) * max_goldens_per_golden,
                )
            else:
                return self.generate_goldens_from_contexts(
                    contexts=contexts,
                    include_expected_output=include_expected_output,
                    max_goldens_per_context=max_goldens_per_golden,
                    source_files=source_files,
                )

    async def a_generate_goldens_from_goldens(
        self,
        goldens: List[Golden],
        max_goldens_per_golden: int = 2,
        include_expected_output: bool = True,
    ) -> List[Golden]:
        # Extract contexts and source files from goldens
        contexts = []
        source_files = []
        for golden in goldens:
            if golden.context is None:
                continue
            contexts.append(golden.context)
            source_files.append(golden.source_file)

        # Extract styles from goldens if not already set
        if not self.set_styling_config:
            example_inputs = random.sample(
                [golden.input for golden in goldens], min(len(goldens), 10)
            )
            styling_prompt = (
                ExtractionTemplate.extract_prompt_structure_from_inputs(
                    example_inputs
                )
            )
            styles = await self._a_generate_schema(
                styling_prompt, PromptStyling, self.model
            )
            styles_json = json.loads(styles.model_dump_json())
            styling_config = StylingConfig(
                **styles_json, expected_output_format=None
            )
            self.styling_config = styling_config

        # Generate goldens from scratch or from contexts if available
        if len(contexts) == 0:
            return await self.a_generate_goldens_from_scratch(
                num_goldens=len(goldens) * max_goldens_per_golden,
            )
        else:
            return await self.a_generate_goldens_from_contexts(
                contexts=contexts,
                include_expected_output=include_expected_output,
                max_goldens_per_context=max_goldens_per_golden,
                source_files=source_files,
            )

    #############################################################
    # Helper Methods for Input Generation
    #############################################################

    async def _a_generate_inputs(self, prompt: str) -> List[SyntheticData]:
        res: SyntheticDataList = await self._a_generate_schema(
            prompt, SyntheticDataList, self.model
        )
        synthetic_data_items = res.data
        return synthetic_data_items

    def _generate_inputs(self, prompt: str) -> List[SyntheticData]:
        res: SyntheticDataList = self._generate_schema(
            prompt, SyntheticDataList, self.model
        )
        synthetic_data_items = res.data
        return synthetic_data_items

    async def _a_rewrite_inputs(
        self,
        context: List[str],
        inputs: List[SyntheticData],
    ) -> Tuple[List[SyntheticData], List[float]]:
        # Evaluate input quality
        scores = []
        filtered_inputs = []
        for item in inputs:
            input = item.input
            score = 0.0
            feedback = ""
            for _ in range(self.filtration_config.max_quality_retries):
                # Evaluate synthetically generated inputs
                evaluation_prompt = FilterTemplate.evaluate_synthetic_inputs(
                    input
                )
                feedback_res: InputFeedback = await self._a_generate_schema(
                    evaluation_prompt,
                    InputFeedback,
                    self.filtration_config.critic_model,
                )
                feedback, score = feedback_res.feedback, feedback_res.score
                if (
                    score
                    >= self.filtration_config.synthetic_input_quality_threshold
                ):
                    break

                # Rewrite input if score below threshold
                rewrite_prompt = SynthesizerTemplate.rewrite_synthetic_inputs(
                    context, input, feedback
                )
                rewritten_res: RewrittenInput = await self._a_generate_schema(
                    rewrite_prompt,
                    RewrittenInput,
                    self.model,
                )
                input = rewritten_res.rewritten_input

            scores.append(score)
            filtered_inputs.append(
                SyntheticData(
                    input=input,
                    used_source_files=item.used_source_files,
                )
            )

        return filtered_inputs, scores

    def _rewrite_inputs(
        self,
        context: List[str],
        inputs: List[SyntheticData],
    ) -> Tuple[List[SyntheticData], List[float]]:
        # Evaluate input quality
        scores = []
        filtered_inputs = []
        for item in inputs:
            input = item.input
            score = 0.0
            feedback = ""
            for _ in range(self.filtration_config.max_quality_retries):
                # Evaluate synthetically generated inputs
                evaluation_prompt = FilterTemplate.evaluate_synthetic_inputs(
                    input
                )
                feedback_res: InputFeedback = self._generate_schema(
                    evaluation_prompt,
                    InputFeedback,
                    self.filtration_config.critic_model,
                )
                feedback, score = feedback_res.feedback, feedback_res.score
                if (
                    score
                    >= self.filtration_config.synthetic_input_quality_threshold
                ):
                    break

                # Rewrite input if score below threshold
                rewrite_prompt = SynthesizerTemplate.rewrite_synthetic_inputs(
                    context, input, feedback
                )
                rewritten_res: RewrittenInput = self._generate_schema(
                    rewrite_prompt,
                    RewrittenInput,
                    self.model,
                )
                input = rewritten_res.rewritten_input

            scores.append(score)
            filtered_inputs.append(
                SyntheticData(
                    input=input,
                    used_source_files=item.used_source_files,
                )
            )

        return filtered_inputs, scores

    #############################################################
    # Helper Methods for Input Evolution
    #############################################################

    def _evolve_input(
        self,
        input: str,
        num_evolutions: int,
        evolutions: Dict[Union[Evolution, PromptEvolution], float],
        context: Optional[List[str]] = None,
        progress: Optional[Progress] = None,
        pbar_evolve_input_id: Optional[int] = None,
        remove_pbar: bool = True,
    ) -> Tuple[str, List[Union[Evolution, PromptEvolution]]]:
        evolved_input = input
        evolutions_used = []
        for _ in range(num_evolutions):
            # Randomize Evolution
            evolution_type = random.choices(
                list(evolutions.keys()), list(evolutions.values())
            )[0]

            # Create Evolution Prompt
            if isinstance(evolution_type, Evolution):
                evolution_method = evolution_map[evolution_type.value]
                prompt = evolution_method(input=evolved_input, context=context)
            elif isinstance(evolution_type, PromptEvolution):
                evolution_method = prompt_evolution_map[evolution_type.value]
                prompt = evolution_method(input=evolved_input)

            # Perform Evolution
            evolved_input = self._generate(prompt)
            evolutions_used.append(evolution_type.value)

            # Update Progress
            update_pbar(progress, pbar_evolve_input_id, remove=remove_pbar)

        return evolved_input, evolutions_used

    async def _a_evolve_input(
        self,
        input: str,
        num_evolutions: int,
        evolutions: Dict[Union[Evolution, PromptEvolution], float],
        context: Optional[List[str]] = None,
        progress: Optional[Progress] = None,
        pbar_evolve_input_id: Optional[int] = None,
        remove_pbar: bool = True,
    ) -> Tuple[str, List[Union[Evolution, PromptEvolution]]]:
        evolved_input = input
        evolutions_used = []
        for _ in range(num_evolutions):
            # Randomize Evolution
            evolution_type = random.choices(
                list(evolutions.keys()), list(evolutions.values())
            )[0]

            # Create Evolution Prompt
            if isinstance(evolution_type, Evolution):
                evolution_method = evolution_map[evolution_type.value]
                prompt = evolution_method(input=evolved_input, context=context)
            elif isinstance(evolution_type, PromptEvolution):
                evolution_method = prompt_evolution_map[evolution_type.value]
                prompt = evolution_method(input=evolved_input)

            # Perform Evolution
            evolved_input = await self._a_generate(prompt)
            evolutions_used.append(evolution_type.value)

            # Update Progress
            update_pbar(progress, pbar_evolve_input_id, remove=remove_pbar)

        return evolved_input, evolutions_used

    ############################################################
    # Helper Methods for LLM Generation
    #############################################################

    def _generate_schema(
        self,
        prompt: str,
        schema: BaseModel,
        model: DeepEvalBaseLLM,
    ) -> BaseModel:
        if is_native_model(model):
            res, cost = model.generate(prompt, schema)
            if self.synthesis_cost is not None and cost is not None:
                self.synthesis_cost += cost
            return res
        else:
            try:
                res = model.generate(prompt, schema=schema)
                return res
            except TypeError:
                res = model.generate(prompt)
                data = trimAndLoadJson(res, self)
                # `SyntheticDataList` is nested, so must be manually processed
                # if custom model doesn't support schema
                if schema == SyntheticDataList:
                    data_list = [SyntheticData(**item) for item in data["data"]]
                    return SyntheticDataList(data=data_list)
                else:
                    return schema(**data)

    async def _a_generate_schema(
        self,
        prompt: str,
        schema: BaseModel,
        model: DeepEvalBaseLLM,
    ) -> BaseModel:
        if is_native_model(model):
            res, cost = await model.a_generate(prompt, schema)
            if self.synthesis_cost is not None and cost is not None:
                self.synthesis_cost += cost
            return res
        else:
            try:
                res = await model.a_generate(prompt, schema=schema)
                return res
            except TypeError:
                res = await model.a_generate(prompt)
                data = trimAndLoadJson(res, self)
                # `SyntheticDataList` is nested, so must be manually processed
                # if custom model doesn't support schema
                if schema == SyntheticDataList:
                    data_list = [SyntheticData(**item) for item in data["data"]]
                    return SyntheticDataList(data=data_list)
                else:
                    return schema(**data)

    def _generate(self, prompt: str) -> str:
        if self.using_native_model:
            res, cost = self.model.generate(prompt)
            if self.synthesis_cost is not None and cost is not None:
                self.synthesis_cost += cost
            return res
        else:
            try:
                res: Response = self.model.generate(prompt, schema=Response)
                return res.response
            except TypeError:
                res = self.model.generate(prompt)
                return res

    async def _a_generate(self, prompt: str) -> str:
        if self.using_native_model:
            res, cost = await self.model.a_generate(prompt)
            if self.synthesis_cost is not None and cost is not None:
                self.synthesis_cost += cost
            return res
        else:
            try:
                res: Response = await self.model.a_generate(
                    prompt, schema=Response
                )
                return res.response
            except TypeError:
                res = await self.model.a_generate(prompt)
                return res

    #############################################################
    # Utilities
    #############################################################

    async def task_wrapper(self, sem, func, *args, **kwargs):
        async with sem:  # Acquire semaphore
            return await func(*args, **kwargs)

    def to_pandas(self):
        try:
            import pandas as pd
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                "Please install pandas to use this method. 'pip install pandas'"
            )
        # Prepare data for the DataFrame
        data = []

        if (
            self.synthetic_goldens is not None
            and len(self.synthetic_goldens) > 0
        ):
            for golden in self.synthetic_goldens:
                # Extract basic fields
                input_text = golden.input
                expected_output = golden.expected_output
                context = golden.context
                actual_output = golden.actual_output
                retrieval_context = golden.retrieval_context
                metadata = golden.additional_metadata
                source_file = golden.source_file

                # Calculate num_context and context_length
                if context is not None:
                    num_context = len(context)
                    context_length = sum(len(c) for c in context)
                else:
                    num_context = None
                    context_length = None

                # Handle metadata
                if metadata is not None:
                    evolutions = metadata.get("evolutions", None)
                    synthetic_input_quality = metadata.get(
                        "synthetic_input_quality", None
                    )
                    context_quality = metadata.get("context_quality", None)
                else:
                    evolutions = None
                    synthetic_input_quality = None
                    context_quality = None

                # Prepare a row for the DataFrame
                row = {
                    "input": input_text,
                    "actual_output": actual_output,
                    "expected_output": expected_output,
                    "context": context,
                    "retrieval_context": retrieval_context,
                    "n_chunks_per_context": num_context,
                    "context_length": context_length,
                    "evolutions": evolutions,
                    "context_quality": context_quality,
                    "synthetic_input_quality": synthetic_input_quality,
                    "source_file": source_file,
                }

                # Append the row to the data list
                data.append(row)
        else:
            for golden in self.synthetic_conversational_goldens:
                # Extract basic fields
                scenario = golden.scenario
                expected_outcome = golden.expected_outcome
                context = golden.context
                metadata = golden.additional_metadata

                # Calculate num_context and context_length
                if context is not None:
                    num_context = len(context)
                    context_length = sum(len(c) for c in context)
                else:
                    num_context = None
                    context_length = None

                # Handle metadata
                if metadata is not None:
                    evolutions = metadata.get("evolutions", None)
                    synthetic_scenario_quality = metadata.get(
                        "synthetic_scenario_quality", None
                    )
                    source_files = metadata.get("source_files", None)
                else:
                    evolutions = None
                    synthetic_scenario_quality = None
                    source_files = None

                # Prepare a row for the DataFrame
                row = {
                    "scenario": scenario,
                    "expected_outcome": expected_outcome,
                    "context": context,
                    "n_chunks_per_context": num_context,
                    "context_length": context_length,
                    "evolutions": evolutions,
                    "synthetic_scenario_quality": synthetic_scenario_quality,
                    "source_files": source_files,
                }

                # Append the row to the data list
                data.append(row)

        # Create the pandas DataFrame
        df = pd.DataFrame(data)

        # Optional: Fill NaN evolutions for better clarity
        df["evolutions"] = df["evolutions"].apply(
            lambda x: x if x is not None else "None"
        )

        return df

    def save_as(
        self,
        file_type: Literal["json", "csv", "jsonl"],
        directory: str,
        file_name: Optional[str] = None,
        quiet: bool = False,
    ) -> str:
        """Save synthetic goldens to a file.

        Args:
            file_type: Type of file to save as ('json', 'csv' or 'jsonl', in
                       any case).
            directory: Directory path where the file will be saved.
            file_name: Optional custom filename without extension. If provided,
                       the file will be saved as "{file_name}.{file_type}".
                       Must not contain file extension or periods.
            quiet: Optional boolean to suppress output messages about the save location.

        Returns:
            Full path to the saved file.

        Raises:
            ValueError: If file_type is invalid, no synthetic goldens exist,
            or file_name contains periods.
        """
        file_type = str(file_type).lower()
        if file_type not in valid_file_types:
            raise ValueError(
                "Invalid file type. Available file types to save as: "
                + ", ".join(valid_file_types)
            )

        if file_name and "." in file_name:
            raise ValueError(
                "file_name should not contain periods or file extensions. "
                "The file extension will be added based on the file_type "
                "parameter."
            )

        if (
            len(self.synthetic_goldens) == 0
            and len(self.synthetic_conversational_goldens) == 0
        ):
            raise ValueError(
                "No synthetic goldens found. Please generate goldens before saving goldens."
            )

        base_name = file_name or datetime.datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        new_filename = f"{base_name}.{file_type}"

        os.makedirs(directory, exist_ok=True)

        full_file_path = os.path.join(directory, new_filename)
        if file_type == "json":
            with open(full_file_path, "w", encoding="utf-8") as file:
                if (
                    self.synthetic_goldens is not None
                    and len(self.synthetic_goldens) > 0
                ):
                    json_data = [
                        {
                            "input": golden.input,
                            "actual_output": golden.actual_output,
                            "expected_output": golden.expected_output,
                            "context": golden.context,
                            "source_file": golden.source_file,
                        }
                        for golden in self.synthetic_goldens
                    ]
                else:
                    json_data = [
                        {
                            "scenario": golden.scenario,
                            "expected_outcome": golden.expected_outcome,
                            "context": golden.context,
                            "source_files": golden.additional_metadata.get(
                                "source_files", None
                            ),
                        }
                        for golden in self.synthetic_conversational_goldens
                    ]
                json.dump(json_data, file, indent=4, ensure_ascii=False)
        elif file_type == "csv":
            with open(
                full_file_path, "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                if (
                    self.synthetic_goldens is not None
                    and len(self.synthetic_goldens) > 0
                ):
                    writer.writerow(
                        [
                            "input",
                            "actual_output",
                            "expected_output",
                            "context",
                            "source_file",
                        ]
                    )
                    for golden in self.synthetic_goldens:
                        writer.writerow(
                            [
                                golden.input,
                                golden.actual_output,
                                golden.expected_output,
                                join_context(golden.context),
                                golden.source_file,
                            ]
                        )
                else:
                    writer.writerow(
                        [
                            "scenario",
                            "expected_outcome",
                            "context",
                            "source_files",
                        ]
                    )
                    for golden in self.synthetic_conversational_goldens:
                        writer.writerow(
                            [
                                golden.scenario,
                                golden.expected_outcome,
                                join_context(golden.context),
                                golden.additional_metadata.get(
                                    "source_files", None
                                ),
                            ]
                        )
        elif file_type == "jsonl":
            with open(full_file_path, "w", encoding="utf-8") as file:
                if (
                    self.synthetic_goldens is not None
                    and len(self.synthetic_goldens) > 0
                ):
                    for golden in self.synthetic_goldens:
                        record = {
                            "input": golden.input,
                            "actual_output": golden.actual_output,
                            "expected_output": golden.expected_output,
                            "context": golden.context,
                            "source_file": golden.source_file,
                        }
                        file.write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )
                else:
                    for golden in self.synthetic_conversational_goldens:
                        record = {
                            "scenario": golden.scenario,
                            "expected_outcome": golden.expected_outcome,
                            "context": golden.context,
                            "source_files": golden.additional_metadata.get(
                                "source_files", None
                            ),
                        }
                        file.write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )
        if not quiet:
            print(f"Synthetic goldens saved at {full_file_path}!")

        return full_file_path

    #############################################################
    # Generate Conversational Goldens from Docs
    #############################################################

    def generate_conversational_goldens_from_docs(
        self,
        document_paths: List[str],
        include_expected_outcome: bool = True,
        max_goldens_per_context: int = 2,
        context_construction_config: Optional[ContextConstructionConfig] = None,
        _send_data=True,
    ) -> List[ConversationalGolden]:
        self.synthetic_conversational_goldens = []
        self.synthesis_cost = 0 if self.using_native_model else None
        if context_construction_config is None:
            context_construction_config = ContextConstructionConfig(
                critic_model=self.model
            )
        if context_construction_config.critic_model is None:
            context_construction_config.critic_model = self.model

        if self.async_mode:
            loop = get_or_create_event_loop()
            goldens = loop.run_until_complete(
                self.a_generate_conversational_goldens_from_docs(
                    document_paths=document_paths,
                    include_expected_outcome=include_expected_outcome,
                    max_goldens_per_context=max_goldens_per_context,
                    context_construction_config=context_construction_config,
                    _reset_cost=False,
                )
            )
        else:
            context_generator = ContextGenerator(
                document_paths=document_paths,
                encoding=context_construction_config.encoding,
                embedder=context_construction_config.embedder,
                chunk_size=context_construction_config.chunk_size,
                chunk_overlap=context_construction_config.chunk_overlap,
                model=context_construction_config.critic_model,
                filter_threshold=context_construction_config.context_quality_threshold,
                similarity_threshold=context_construction_config.context_similarity_threshold,
                max_retries=context_construction_config.max_retries,
            )
            num_contexts = (
                context_construction_config.max_contexts_per_document
                * len(document_paths)
            )
            total_goldens = num_contexts * max_goldens_per_context

            with synthesizer_progress_context(
                method="docs",
                evaluation_model=self.model.get_model_name(),
                num_evolutions=self.evolution_config.num_evolutions,
                evolutions=self.evolution_config.evolutions,
                embedder=context_construction_config.embedder.get_model_name(),
                max_generations=total_goldens,
                pbar_total=3 + num_contexts,
            ) as (progress, pbar_id), progress:

                # Generate contexts
                contexts, source_files, context_scores = (
                    context_generator.generate_contexts(
                        max_contexts_per_source_file=context_construction_config.max_contexts_per_document,
                        min_contexts_per_source_file=context_construction_config.min_contexts_per_document,
                        max_context_size=context_construction_config.max_context_length,
                        min_context_size=context_construction_config.min_context_length,
                        progress=progress,
                        pbar_id=pbar_id,
                    )
                )
                if self.synthesis_cost:
                    self.synthesis_cost += context_generator.total_cost
                print_synthesizer_status(
                    SynthesizerStatus.SUCCESS,
                    "Context Construction",
                    f"Utilizing {len(set(chain.from_iterable(contexts)))} out of {context_generator.total_chunks} chunks.",
                )
                advance = max(num_contexts - len(contexts), 0)
                (update_pbar(progress, pbar_id, advance) if advance else None)

                contexts_with_sources = self._build_contexts_with_sources(
                    contexts=contexts,
                    source_files=source_files,
                    context_scores=context_scores,
                )
                if context_construction_config.allow_cross_file_contexts:
                    contexts_with_sources = self._merge_cross_file_contexts(
                        contexts_with_sources,
                        context_construction_config.embedder,
                        context_construction_config.target_files_per_context,
                        context_construction_config.max_files_per_context,
                    )

                # Generate conversational goldens from contexts
                goldens = self.generate_conversational_goldens_from_contexts(
                    contexts=[item.context for item in contexts_with_sources],
                    include_expected_outcome=include_expected_outcome,
                    max_goldens_per_context=max_goldens_per_context,
                    source_files=[
                        item.source_files for item in contexts_with_sources
                    ],
                    context_chunk_source_files=[
                        item.chunk_source_files or []
                        for item in contexts_with_sources
                    ],
                    target_files_per_context=context_construction_config.target_files_per_context,
                    _context_scores=[
                        item.score if item.score is not None else 0.0
                        for item in contexts_with_sources
                    ],
                    _progress=progress,
                    _pbar_id=pbar_id,
                    _send_data=False,
                    _reset_cost=False,
                )
                if self.cost_tracking and self.using_native_model:
                    print(f"💰 API cost: {self.synthesis_cost:.6f}")
                if _send_data:
                    pass
                remove_pbars(
                    progress,
                    [
                        context_generator.pbar_generate_contexts_id,
                        context_generator.pbar_chunk_docs_id,
                        context_generator.pbar_load_docs_id,
                        pbar_id,
                    ],
                )

        return goldens

    async def a_generate_conversational_goldens_from_docs(
        self,
        document_paths: List[str],
        include_expected_outcome: bool = True,
        max_goldens_per_context: int = 2,
        context_construction_config: Optional[ContextConstructionConfig] = None,
        _reset_cost=True,
    ):
        if context_construction_config is None:
            context_construction_config = ContextConstructionConfig(
                critic_model=self.model
            )
        if context_construction_config.critic_model is None:
            context_construction_config.critic_model = self.model
        if _reset_cost:
            self.synthesis_cost = 0 if self.using_native_model else None
            self.synthetic_conversational_goldens = []

        context_generator = ContextGenerator(
            document_paths=document_paths,
            encoding=context_construction_config.encoding,
            embedder=context_construction_config.embedder,
            chunk_size=context_construction_config.chunk_size,
            chunk_overlap=context_construction_config.chunk_overlap,
            model=context_construction_config.critic_model,
            filter_threshold=context_construction_config.context_quality_threshold,
            similarity_threshold=context_construction_config.context_similarity_threshold,
            max_retries=context_construction_config.max_retries,
        )
        num_contexts = (
            context_construction_config.max_contexts_per_document
            * len(document_paths)
        )
        total_goldens = num_contexts * max_goldens_per_context

        with synthesizer_progress_context(
            method="docs",
            evaluation_model=self.model.get_model_name(),
            num_evolutions=self.evolution_config.num_evolutions,
            evolutions=self.evolution_config.evolutions,
            embedder=context_construction_config.embedder.get_model_name(),
            max_generations=total_goldens,
            pbar_total=3 + num_contexts,
        ) as (progress, pbar_id), progress:

            # Generate contexts
            contexts, source_files, context_scores = (
                await context_generator.a_generate_contexts(
                    max_contexts_per_source_file=context_construction_config.max_contexts_per_document,
                    min_contexts_per_source_file=context_construction_config.min_contexts_per_document,
                    max_context_size=context_construction_config.max_context_length,
                    min_context_size=context_construction_config.min_context_length,
                    progress=progress,
                    pbar_id=pbar_id,
                )
            )
            if self.synthesis_cost:
                self.synthesis_cost += context_generator.total_cost
            print_synthesizer_status(
                SynthesizerStatus.SUCCESS,
                "Context Construction",
                f"Utilizing {len(set(chain.from_iterable(contexts)))} out of {context_generator.total_chunks} chunks.",
            )
            advance = max(num_contexts - len(contexts), 0)
            (update_pbar(progress, pbar_id, advance) if advance else None)

            contexts_with_sources = self._build_contexts_with_sources(
                contexts=contexts,
                source_files=source_files,
                context_scores=context_scores,
            )
            if context_construction_config.allow_cross_file_contexts:
                contexts_with_sources = await self._a_merge_cross_file_contexts(
                    contexts_with_sources,
                    context_construction_config.embedder,
                    context_construction_config.target_files_per_context,
                    context_construction_config.max_files_per_context,
                )

            # Generate conversational goldens from contexts
            goldens = await self.a_generate_conversational_goldens_from_contexts(
                contexts=[item.context for item in contexts_with_sources],
                include_expected_outcome=include_expected_outcome,
                max_goldens_per_context=max_goldens_per_context,
                source_files=[
                    item.source_files for item in contexts_with_sources
                ],
                context_chunk_source_files=[
                    item.chunk_source_files or []
                    for item in contexts_with_sources
                ],
                target_files_per_context=context_construction_config.target_files_per_context,
                _context_scores=[
                    item.score if item.score is not None else 0.0
                    for item in contexts_with_sources
                ],
                _progress=progress,
                _pbar_id=pbar_id,
                _reset_cost=False,
            )
            if _reset_cost and self.cost_tracking and self.using_native_model:
                print(f"💰 API cost: {self.synthesis_cost:.6f}")
            remove_pbars(
                progress,
                [
                    context_generator.pbar_generate_contexts_id,
                    context_generator.pbar_chunk_docs_id,
                    context_generator.pbar_load_docs_id,
                    pbar_id,
                ],
            )
            self.synthetic_conversational_goldens.extend(goldens)
            return goldens

    #############################################################
    # Generate Conversational Goldens from Contexts
    #############################################################

    def generate_conversational_goldens_from_contexts(
        self,
        contexts: List[List[str]],
        include_expected_outcome: bool = True,
        max_goldens_per_context: int = 2,
        source_files: Optional[List[Union[str, List[str]]]] = None,
        context_chunk_source_files: Optional[List[List[str]]] = None,
        target_files_per_context: Optional[int] = None,
        _context_scores: Optional[List[float]] = None,
        _progress: Optional[Progress] = None,
        _pbar_id: Optional[int] = None,
        _send_data: bool = True,
        _reset_cost: bool = True,
    ) -> List[ConversationalGolden]:
        if _reset_cost:
            self.synthetic_conversational_goldens = []
            self.synthesis_cost = 0 if self.using_native_model else None
        goldens: List[ConversationalGolden] = []

        if self.async_mode:
            loop = get_or_create_event_loop()
            goldens.extend(
                loop.run_until_complete(
                    self.a_generate_conversational_goldens_from_contexts(
                        contexts=contexts,
                        include_expected_outcome=include_expected_outcome,
                        max_goldens_per_context=max_goldens_per_context,
                        source_files=source_files,
                        context_chunk_source_files=context_chunk_source_files,
                        target_files_per_context=target_files_per_context,
                        _context_scores=_context_scores,
                    )
                )
            )
        else:
            with synthesizer_progress_context(
                method="default",
                num_evolutions=self.evolution_config.num_evolutions,
                evolutions=self.evolution_config.evolutions,
                evaluation_model=self.model.get_model_name(),
                embedder=None,
                max_generations=len(contexts) * max_goldens_per_context,
                async_mode=False,
                progress=_progress,
                pbar_id=_pbar_id,
                pbar_total=len(contexts),
            ) as (progress, pbar_id), (
                progress if _progress is None else nullcontext()
            ):

                for context_index, context in enumerate(contexts):
                    formatted_context = self._format_context_with_sources(
                        context=context,
                        chunk_source_files=(
                            context_chunk_source_files[context_index]
                            if context_chunk_source_files is not None
                            and context_index < len(context_chunk_source_files)
                            else None
                        ),
                    )
                    # Calculate pbar lengths
                    should_style = (
                        self.conversational_styling_config.participant_roles
                        or self.conversational_styling_config.scenario_context
                        or self.conversational_styling_config.conversational_task
                    )
                    pbar_len_style = 1 if should_style else 0
                    pbar_len_expected_outcome = (
                        1 if include_expected_outcome else 0
                    )
                    pbar_len_evolve = (
                        self.evolution_config.num_evolutions
                        + pbar_len_style
                        + pbar_len_expected_outcome
                    )

                    # Add pbars
                    pbar_generate_goldens_id = add_pbar(
                        progress,
                        f"\t⚡ Generating conversational goldens from context #{context_index}",
                        total=1 + max_goldens_per_context,
                    )
                    pbar_generate_scenarios_id = add_pbar(
                        progress,
                        f"\t\t💡 Generating {max_goldens_per_context} scenario(s)",
                        total=2,
                    )
                    pbar_evolve_scenario_ids = []
                    for i in range(max_goldens_per_context):
                        pbar_evolve_scenario_ids.append(
                            add_pbar(
                                progress,
                                f"\t\t🧬 Evolving scenario #{i}",
                                total=pbar_len_evolve,
                            )
                        )

                    # Generate scenarios
                    prompt = SynthesizerTemplate.generate_synthetic_scenarios(
                        context=formatted_context,
                        max_goldens_per_context=max_goldens_per_context,
                        scenario_context=self.conversational_styling_config.scenario_context,
                        conversational_task=self.conversational_styling_config.conversational_task,
                        participant_roles=self.conversational_styling_config.participant_roles,
                        available_source_files=(
                            source_files[context_index]
                            if source_files is not None
                            and context_index < len(source_files)
                            and isinstance(source_files[context_index], list)
                            else None
                        ),
                        target_files_per_context=target_files_per_context,
                    )
                    synthetic_scenarios = self._generate_scenarios(prompt)
                    update_pbar(
                        progress, pbar_generate_scenarios_id, remove=False
                    )

                    # Qualify scenarios
                    qualified_synthetic_scenarios: List[ConversationalScenario]
                    scores: List[float]
                    qualified_synthetic_scenarios, scores = (
                        self._rewrite_scenarios(
                            formatted_context, synthetic_scenarios
                        )
                    )
                    update_pbar(
                        progress, pbar_generate_scenarios_id, remove=False
                    )
                    update_pbar(
                        progress, pbar_generate_goldens_id, remove=False
                    )

                    for scenario_index, data in enumerate(
                        qualified_synthetic_scenarios
                    ):
                        context_source_files: List[str] = []
                        if source_files is not None and context_index < len(
                            source_files
                        ):
                            context_source = source_files[context_index]
                            if isinstance(context_source, list):
                                context_source_files = context_source
                            elif context_source:
                                context_source_files = [context_source]

                        # Evolve scenario
                        evolved_scenario, evolutions_used = (
                            self._evolve_scenario(
                                scenario=data.scenario,
                                context=formatted_context,
                                num_evolutions=self.evolution_config.num_evolutions,
                                evolutions=self.evolution_config.evolutions,
                                progress=progress,
                                pbar_evolve_scenario_id=pbar_evolve_scenario_ids[
                                    scenario_index
                                ],
                                remove_pbar=False,
                            )
                        )

                        if should_style:
                            prompt = SynthesizerTemplate.rewrite_evolved_scenario(
                                participant_roles=self.conversational_styling_config.participant_roles,
                                evolved_scenario=evolved_scenario,
                                scenario_context=self.conversational_styling_config.scenario_context,
                                conversational_task=self.conversational_styling_config.conversational_task,
                            )
                            update_pbar(
                                progress,
                                pbar_evolve_scenario_ids[scenario_index],
                                remove=False,
                            )
                            res: ConversationalScenario = self._generate_schema(
                                prompt,
                                ConversationalScenario,
                                self.model,
                            )
                            evolved_scenario = res.scenario

                        # Synthesize ConversationalGolden
                        golden = ConversationalGolden(
                            scenario=evolved_scenario,
                            context=context,
                            additional_metadata={
                                "evolutions": evolutions_used,
                                "synthetic_scenario_quality": scores[
                                    scenario_index
                                ],
                                "context_quality": (
                                    _context_scores[context_index]
                                    if _context_scores is not None
                                    else None
                                ),
                                "source_files": (
                                    context_source_files[0]
                                    if context_source_files
                                    else None
                                ),
                                "context_source_files": context_source_files,
                                "used_source_files": (
                                    data.used_source_files or []
                                ),
                            },
                        )

                        # Generate expected outcome
                        if include_expected_outcome:
                            prompt = SynthesizerTemplate.generate_synthetic_expected_outcome_conversational(
                                scenario=golden.scenario,
                                context="\n".join(golden.context),
                                expected_outcome_format=self.conversational_styling_config.expected_outcome_format,
                            )
                            res = self._generate(prompt)
                            golden.expected_outcome = res
                            update_pbar(
                                progress,
                                pbar_evolve_scenario_ids[scenario_index],
                                remove=False,
                            )

                        goldens.append(golden)
                        update_pbar(
                            progress, pbar_generate_goldens_id, remove=False
                        )

                    # Add remaining progress if not enough goldens generated
                    update_pbar(progress, pbar_id, remove=False)
                    remove_pbars(
                        progress,
                        pbar_evolve_scenario_ids
                        + [
                            pbar_generate_scenarios_id,
                            pbar_generate_goldens_id,
                        ],
                    )

                # Remove pbar if not from docs
                remove_pbars(progress, [pbar_id]) if _progress is None else None

        if _send_data:
            pass
        if _reset_cost and self.cost_tracking and self.using_native_model:
            print(f"💰 API cost: {self.synthesis_cost:.6f}")
        self.synthetic_conversational_goldens.extend(goldens)
        return goldens

    async def a_generate_conversational_goldens_from_contexts(
        self,
        contexts: List[List[str]],
        include_expected_outcome: bool = True,
        max_goldens_per_context: int = 2,
        source_files: Optional[List[Union[str, List[str]]]] = None,
        context_chunk_source_files: Optional[List[List[str]]] = None,
        target_files_per_context: Optional[int] = None,
        _context_scores: Optional[List[float]] = None,
        _progress: Optional[Progress] = None,
        _pbar_id: Optional[int] = None,
        _reset_cost: bool = True,
    ) -> List[ConversationalGolden]:
        if _reset_cost:
            self.synthetic_conversational_goldens = []
            self.synthesis_cost = 0 if self.using_native_model else None
        context_semaphore = asyncio.Semaphore(self.max_concurrent)
        worker_semaphore = asyncio.Semaphore(self.max_concurrent)
        goldens: List[ConversationalGolden] = []

        with synthesizer_progress_context(
            method="default",
            num_evolutions=self.evolution_config.num_evolutions,
            evolutions=self.evolution_config.evolutions,
            evaluation_model=self.model.get_model_name(),
            embedder=None,
            max_generations=len(contexts) * max_goldens_per_context,
            async_mode=True,
            pbar_id=_pbar_id,
            pbar_total=len(contexts),
            progress=_progress,
        ) as (progress, pbar_id), (
            progress if _progress is None else nullcontext()
        ):
            tasks = [
                self.task_wrapper(
                    context_semaphore,
                    self._a_generate_conversational_from_context,
                    semaphore=worker_semaphore,
                    context=context,
                    goldens=goldens,
                    include_expected_outcome=include_expected_outcome,
                    max_goldens_per_context=max_goldens_per_context,
                    source_files=source_files,
                    context_chunk_source_files=context_chunk_source_files,
                    target_files_per_context=target_files_per_context,
                    context_index=index,
                    progress=progress,
                    pbar_id=pbar_id,
                    context_scores=_context_scores,
                )
                for index, context in enumerate(contexts)
            ]
            await asyncio.gather(*tasks)
            remove_pbars(progress, [pbar_id]) if _progress is None else None

        if _reset_cost and self.cost_tracking and self.using_native_model:
            print(f"💰 API cost: {self.synthesis_cost:.6f}")
        return goldens

    async def _a_generate_conversational_from_context(
        self,
        semaphore: asyncio.Semaphore,
        context: List[str],
        goldens: List[ConversationalGolden],
        include_expected_outcome: bool,
        max_goldens_per_context: int,
        source_files: Optional[List[Union[str, List[str]]]],
        context_index: int,
        context_chunk_source_files: Optional[List[List[str]]] = None,
        target_files_per_context: Optional[int] = None,
        progress: Optional[Progress] = None,
        pbar_id: Optional[int] = None,
        context_scores: Optional[List[float]] = None,
    ):
        # Calculate pbar lengths
        should_style = (
            self.conversational_styling_config.participant_roles
            or self.conversational_styling_config.scenario_context
            or self.conversational_styling_config.conversational_task
        )
        pbar_len_style = 1 if should_style else 0
        pbar_len_expected_outcome = 1 if include_expected_outcome else 0
        pbar_len_evolve = (
            self.evolution_config.num_evolutions
            + pbar_len_style
            + pbar_len_expected_outcome
        )

        # Add pbars
        pbar_generate_goldens_id = add_pbar(
            progress,
            f"\t⚡ Generating conversational goldens from context #{context_index}",
            total=1 + max_goldens_per_context,
        )
        pbar_generate_scenarios_id = add_pbar(
            progress,
            f"\t\t💡 Generating {max_goldens_per_context} scenario(s)",
            total=2,
        )
        pbar_evolve_scenario_ids = []
        for i in range(max_goldens_per_context):
            pbar_evolve_scenario_ids.append(
                add_pbar(
                    progress,
                    f"\t\t🧬 Evolving scenario #{i}",
                    total=pbar_len_evolve,
                )
            )

        # Generate scenarios
        formatted_context = self._format_context_with_sources(
            context=context,
            chunk_source_files=(
                context_chunk_source_files[context_index]
                if context_chunk_source_files is not None
                and context_index < len(context_chunk_source_files)
                else None
            ),
        )
        prompt = SynthesizerTemplate.generate_synthetic_scenarios(
            context=formatted_context,
            max_goldens_per_context=max_goldens_per_context,
            scenario_context=self.conversational_styling_config.scenario_context,
            conversational_task=self.conversational_styling_config.conversational_task,
            participant_roles=self.conversational_styling_config.participant_roles,
            available_source_files=(
                source_files[context_index]
                if source_files is not None
                and context_index < len(source_files)
                and isinstance(source_files[context_index], list)
                else None
            ),
            target_files_per_context=target_files_per_context,
        )
        synthetic_scenarios: List[ConversationalScenario] = (
            await self._a_generate_scenarios(prompt)
        )
        # Limit the length of the synthetic scenarios to the maximum allowed
        synthetic_scenarios = synthetic_scenarios[:max_goldens_per_context]
        update_pbar(progress, pbar_generate_scenarios_id, remove=False)

        # Qualify scenarios
        qualified_synthetic_scenarios: List[ConversationalScenario]
        scores: List[float]
        qualified_synthetic_scenarios, scores = await self._a_rewrite_scenarios(
            formatted_context, synthetic_scenarios
        )
        update_pbar(progress, pbar_generate_scenarios_id, remove=False)
        update_pbar(progress, pbar_generate_goldens_id, remove=False)

        # Helper function to process each scenario in parallel
        async def process_scenario(
            scenario_index: int,
            data: ConversationalScenario,
            progress: Optional[Progress] = None,
        ):
            context_source_files: List[str] = []
            if source_files is not None and context_index < len(source_files):
                context_source = source_files[context_index]
                if isinstance(context_source, list):
                    context_source_files = context_source
                elif context_source:
                    context_source_files = [context_source]

            # Evolve scenario
            evolved_scenario, evolutions_used = await self._a_evolve_scenario(
                scenario=data.scenario,
                context=formatted_context,
                num_evolutions=self.evolution_config.num_evolutions,
                evolutions=self.evolution_config.evolutions,
                progress=progress,
                pbar_evolve_scenario_id=pbar_evolve_scenario_ids[
                    scenario_index
                ],
                remove_pbar=False,
            )

            if should_style:
                prompt = SynthesizerTemplate.rewrite_evolved_scenario(
                    participant_roles=self.conversational_styling_config.participant_roles,
                    evolved_scenario=evolved_scenario,
                    scenario_context=self.conversational_styling_config.scenario_context,
                    conversational_task=self.conversational_styling_config.conversational_task,
                )
                res: ConversationalScenario = await self._a_generate_schema(
                    prompt,
                    ConversationalScenario,
                    self.model,
                )
                evolved_scenario = res.scenario
                update_pbar(
                    progress,
                    pbar_evolve_scenario_ids[scenario_index],
                    remove=False,
                )

            # Generate expected outcome
            expected_outcome = None
            if include_expected_outcome:
                expected_outcome_prompt = SynthesizerTemplate.generate_synthetic_expected_outcome_conversational(
                    scenario=evolved_scenario,
                    context="\n".join(context),
                    expected_outcome_format=self.conversational_styling_config.expected_outcome_format,
                )
                expected_outcome = await self._a_generate(
                    expected_outcome_prompt
                )
                update_pbar(
                    progress,
                    pbar_evolve_scenario_ids[scenario_index],
                    remove=False,
                )

            # Create ConversationalGolden
            golden = ConversationalGolden(
                scenario=evolved_scenario,
                context=context,
                expected_outcome=expected_outcome,
                additional_metadata={
                    "evolutions": evolutions_used,
                    "synthetic_scenario_quality": scores[scenario_index],
                    "source_files": (
                        context_source_files[0]
                        if context_source_files
                        else None
                    ),
                    "context_source_files": context_source_files,
                    "used_source_files": (data.used_source_files or []),
                },
            )
            update_pbar(progress, pbar_generate_goldens_id, remove=False)
            return golden

        # Process all scenarios in parallel using asyncio.gather
        tasks = [
            self.task_wrapper(
                semaphore, process_scenario, index, data, progress
            )
            for index, data in enumerate(qualified_synthetic_scenarios)
        ]
        results = await asyncio.gather(*tasks)

        # Add remaining progress if not enough goldens generated
        update_pbar(progress, pbar_id, remove=False)
        remove_pbars(
            progress,
            pbar_evolve_scenario_ids
            + [pbar_generate_scenarios_id, pbar_generate_goldens_id],
        )
        goldens.extend(results)

    #############################################################
    # Generate Conversational Goldens from Scratch
    #############################################################

    async def a_generate_conversational_goldens_from_scratch(
        self,
        num_goldens: int,
    ) -> List[ConversationalGolden]:
        if (
            self.conversational_styling_config.scenario_context is None
            or self.conversational_styling_config.conversational_task is None
            or self.conversational_styling_config.participant_roles is None
        ):
            raise TypeError(
                "`scenario_context`, `conversational_task`, and `participant_roles` in `conversational_styling_config` must not be None when generating conversational goldens from scratch."
            )
        self.synthetic_conversational_goldens = []
        self.synthesis_cost = 0 if self.using_native_model else None
        semaphore = asyncio.Semaphore(self.max_concurrent)

        transformed_evolutions = self.transform_distribution(
            self.evolution_config.evolutions
        )
        goldens: List[ConversationalGolden] = []

        with synthesizer_progress_context(
            method="Scratch",
            num_evolutions=self.evolution_config.num_evolutions,
            evolutions=transformed_evolutions,
            evaluation_model=self.model.get_model_name(),
            embedder=None,
            max_generations=num_goldens,
            async_mode=True,
            pbar_total=num_goldens + 1,
        ) as (progress, pbar_id), progress:
            # Generate scenarios
            prompt = PromptSynthesizerTemplate.generate_synthetic_conversational_scenarios(
                scenario=self.conversational_styling_config.scenario_context,
                conversational_task=self.conversational_styling_config.conversational_task,
                participant_roles=self.conversational_styling_config.participant_roles,
                num_goldens=num_goldens,
            )
            synthetic_data = self._generate_scenarios(prompt)
            update_pbar(progress, pbar_id)

            # Evolve scenarios
            async def evolve_scenario(i, data: ConversationalScenario):
                pbar_evolve_scenario_id = add_pbar(
                    progress,
                    f"      🧬 Evolving scenarios (#{i})",
                    total=self.evolution_config.num_evolutions,
                )
                evolved_scenarios = await self.task_wrapper(
                    semaphore,
                    self._a_evolve_scenario,
                    scenario=data.scenario,
                    num_evolutions=self.evolution_config.num_evolutions,
                    evolutions=transformed_evolutions,
                    progress=progress,
                    pbar_evolve_scenario_id=pbar_evolve_scenario_id,
                )
                update_pbar(progress, pbar_id)
                return evolved_scenarios

            tasks = [
                evolve_scenario(i, data)
                for i, data in enumerate(synthetic_data)
            ]
            evolved_scenarios_list = await asyncio.gather(*tasks)

            # Synthesize ConversationalGoldens
            goldens = [
                ConversationalGolden(
                    scenario=evolved_scenario,
                    additional_metadata={"evolutions": evolutions},
                )
                for evolved_scenario, evolutions in evolved_scenarios_list
            ]

        self.synthetic_conversational_goldens.extend(goldens)
        return goldens

    def generate_conversational_goldens_from_scratch(
        self,
        num_goldens: int,
        _send_data: bool = True,
    ) -> List[ConversationalGolden]:
        if (
            self.conversational_styling_config.scenario_context is None
            or self.conversational_styling_config.conversational_task is None
            or self.conversational_styling_config.participant_roles is None
        ):
            raise TypeError(
                "`scenario_context`, `conversational_task`, and `participant_roles` in `conversational_styling_config` must not be None when generating conversational goldens from scratch."
            )
        self.synthetic_conversational_goldens = []
        self.synthesis_cost = 0 if self.using_native_model else None

        transformed_evolutions = self.transform_distribution(
            self.evolution_config.evolutions
        )
        goldens: List[ConversationalGolden] = []
        if self.async_mode:
            loop = get_or_create_event_loop()
            goldens.extend(
                loop.run_until_complete(
                    self.a_generate_conversational_goldens_from_scratch(
                        num_goldens=num_goldens,
                    )
                )
            )
        else:
            with synthesizer_progress_context(
                method="Scratch",
                num_evolutions=self.evolution_config.num_evolutions,
                evolutions=transformed_evolutions,
                evaluation_model=self.model.get_model_name(),
                embedder=None,
                max_generations=num_goldens,
                async_mode=False,
                pbar_total=num_goldens + 1,
            ) as (progress, pbar_id), progress:

                # Generate scenarios
                prompt = PromptSynthesizerTemplate.generate_synthetic_conversational_scenarios(
                    scenario=self.conversational_styling_config.scenario_context,
                    conversational_task=self.conversational_styling_config.conversational_task,
                    participant_roles=self.conversational_styling_config.participant_roles,
                    num_goldens=num_goldens,
                )
                synthetic_data = self._generate_scenarios(prompt)
                update_pbar(progress, pbar_id)

                # Evolve scenarios
                evolved_scenarios = []
                for i, data in enumerate(synthetic_data):
                    pbar_evolve_scenario_id = add_pbar(
                        progress,
                        f"      🧬 Evolving scenarios (#{i})",
                        total=self.evolution_config.num_evolutions,
                    )
                    evolved_scenario, evolutions_used = self._evolve_scenario(
                        scenario=data.scenario,
                        num_evolutions=self.evolution_config.num_evolutions,
                        evolutions=transformed_evolutions,
                        progress=progress,
                        pbar_evolve_scenario_id=pbar_evolve_scenario_id,
                    )
                    evolved_scenarios.append(evolved_scenario)
                    update_pbar(progress, pbar_id)

                # Synthesize ConversationalGoldens
                for evolved_scenario in evolved_scenarios:
                    golden = ConversationalGolden(
                        scenario=evolved_scenario,
                        additional_metadata={"evolutions": evolutions_used},
                    )
                    goldens.append(golden)

        # Wrap up Synthesis
        self.synthetic_conversational_goldens.extend(goldens)
        if _send_data:
            pass
        return goldens

    #############################################################
    # Helper Methods for Scenario Generation
    #############################################################

    async def _a_generate_scenarios(
        self, prompt: str
    ) -> List[ConversationalScenario]:
        res: ConversationalScenarioList = await self._a_generate_schema(
            prompt, ConversationalScenarioList, self.model
        )
        synthetic_scenario_items = res.data
        return synthetic_scenario_items

    def _generate_scenarios(self, prompt: str) -> List[ConversationalScenario]:
        res: ConversationalScenarioList = self._generate_schema(
            prompt, ConversationalScenarioList, self.model
        )
        synthetic_scenario_items = res.data
        return synthetic_scenario_items

    async def _a_rewrite_scenarios(
        self,
        context: List[str],
        scenarios: List[ConversationalScenario],
    ) -> Tuple[List[ConversationalScenario], List[float]]:
        # Evaluate scenario quality
        scores = []
        filtered_scenarios = []
        for item in scenarios:
            scenario = item.scenario
            for _ in range(self.filtration_config.max_quality_retries):
                # Evaluate synthetically generated scenarios
                evaluation_prompt = FilterTemplate.evaluate_synthetic_scenarios(
                    scenario
                )
                feedback_res: ScenarioFeedback = await self._a_generate_schema(
                    evaluation_prompt,
                    ScenarioFeedback,
                    self.filtration_config.critic_model,
                )
                feedback, score = feedback_res.feedback, feedback_res.score
                if (
                    score
                    >= self.filtration_config.synthetic_input_quality_threshold
                ):
                    break

                # Rewrite scenario if score below threshold
                rewrite_prompt = (
                    SynthesizerTemplate.rewrite_synthetic_scenarios(
                        context, scenario, feedback
                    )
                )
                rewritten_res: RewrittenScenario = (
                    await self._a_generate_schema(
                        rewrite_prompt,
                        RewrittenScenario,
                        self.model,
                    )
                )
                scenario = rewritten_res.rewritten_scenario

            scores.append(score)
            filtered_scenarios.append(
                ConversationalScenario(
                    scenario=scenario,
                    used_source_files=item.used_source_files,
                )
            )

        return filtered_scenarios, scores

    def _rewrite_scenarios(
        self,
        context: List[str],
        scenarios: List[ConversationalScenario],
    ) -> Tuple[List[ConversationalScenario], List[float]]:
        # Evaluate scenario quality
        scores = []
        filtered_scenarios = []
        for item in scenarios:
            scenario = item.scenario
            for _ in range(self.filtration_config.max_quality_retries):
                # Evaluate synthetically generated scenarios
                evaluation_prompt = FilterTemplate.evaluate_synthetic_scenarios(
                    scenario
                )
                feedback_res: ScenarioFeedback = self._generate_schema(
                    evaluation_prompt,
                    ScenarioFeedback,
                    self.filtration_config.critic_model,
                )
                feedback, score = feedback_res.feedback, feedback_res.score
                if (
                    score
                    >= self.filtration_config.synthetic_input_quality_threshold
                ):
                    break

                # Rewrite scenario if score below threshold
                rewrite_prompt = (
                    SynthesizerTemplate.rewrite_synthetic_scenarios(
                        context, scenario, feedback
                    )
                )
                rewritten_res: RewrittenScenario = self._generate_schema(
                    rewrite_prompt,
                    RewrittenScenario,
                    self.model,
                )
                scenario = rewritten_res.rewritten_scenario

            scores.append(score)
            filtered_scenarios.append(
                ConversationalScenario(
                    scenario=scenario,
                    used_source_files=item.used_source_files,
                )
            )

        return filtered_scenarios, scores

    #############################################################
    # Helper Methods for Scenario Evolution
    #############################################################

    def _evolve_scenario(
        self,
        scenario: str,
        num_evolutions: int,
        evolutions: Dict[Union[Evolution, PromptEvolution], float],
        context: Optional[List[str]] = None,
        progress: Optional[Progress] = None,
        pbar_evolve_scenario_id: Optional[int] = None,
        remove_pbar: bool = True,
    ) -> Tuple[str, List[Union[Evolution, PromptEvolution]]]:
        evolved_scenario = scenario
        evolutions_used = []
        for _ in range(num_evolutions):
            # Randomize Evolution
            evolution_type = random.choices(
                list(evolutions.keys()), list(evolutions.values())
            )[0]

            # Create Evolution Prompt
            if isinstance(evolution_type, Evolution):
                evolution_method = conversational_evolution_map[
                    evolution_type.value
                ]
                prompt = evolution_method(
                    scenario=evolved_scenario, context=context
                )
            elif isinstance(evolution_type, PromptEvolution):
                evolution_method = conversational_prompt_evolution_map[
                    evolution_type.value
                ]
                prompt = evolution_method(scenario=evolved_scenario)

            # Perform Evolution
            evolved_scenario = self._generate(prompt)
            evolutions_used.append(evolution_type.value)

            # Update Progress
            update_pbar(progress, pbar_evolve_scenario_id, remove=remove_pbar)
        return evolved_scenario, evolutions_used

    async def _a_evolve_scenario(
        self,
        scenario: str,
        num_evolutions: int,
        evolutions: Dict[Union[Evolution, PromptEvolution], float],
        context: Optional[List[str]] = None,
        progress: Optional[Progress] = None,
        pbar_evolve_scenario_id: Optional[int] = None,
        remove_pbar: bool = True,
    ) -> Tuple[str, List[Union[Evolution, PromptEvolution]]]:
        evolved_scenario = scenario
        evolutions_used = []
        for _ in range(num_evolutions):
            # Randomize Evolution
            evolution_type = random.choices(
                list(evolutions.keys()), list(evolutions.values())
            )[0]

            # Create Evolution Prompt
            if isinstance(evolution_type, Evolution):
                evolution_method = conversational_evolution_map[
                    evolution_type.value
                ]
                prompt = evolution_method(
                    scenario=evolved_scenario, context=context
                )
            elif isinstance(evolution_type, PromptEvolution):
                evolution_method = conversational_prompt_evolution_map[
                    evolution_type.value
                ]
                prompt = evolution_method(scenario=evolved_scenario)

            # Perform Evolution
            evolved_scenario = await self._a_generate(prompt)
            evolutions_used.append(evolution_type.value)

            # Update Progress
            update_pbar(progress, pbar_evolve_scenario_id, remove=remove_pbar)

        return evolved_scenario, evolutions_used

    #############################################################
    # Generate Conversational Goldens from Goldens
    #############################################################

    def generate_conversational_goldens_from_goldens(
        self,
        goldens: List[ConversationalGolden],
        max_goldens_per_golden: int = 2,
        include_expected_outcome: bool = True,
    ) -> List[ConversationalGolden]:
        self.synthetic_conversational_goldens = []
        if self.async_mode:
            loop = get_or_create_event_loop()
            result = loop.run_until_complete(
                self.a_generate_conversational_goldens_from_goldens(
                    goldens=goldens,
                    max_goldens_per_golden=max_goldens_per_golden,
                    include_expected_outcome=include_expected_outcome,
                )
            )
            self.synthetic_conversational_goldens.extend(result)
            return result
        else:
            # Extract contexts and source files from conversational goldens
            contexts = []
            for golden in goldens:
                if golden.context is None:
                    continue
                contexts.append(golden.context)

            # Extract styles from conversational goldens if not already set
            if not self.set_conversational_styling_config:
                example_scenarios = random.sample(
                    [golden.scenario for golden in goldens],
                    min(len(goldens), 10),
                )
                styling_prompt = ExtractionTemplate.extract_conversational_structure_from_scenarios(
                    example_scenarios
                )
                styles = self._generate_schema(
                    styling_prompt, ConversationalPromptStyling, self.model
                )
                styles_json = json.loads(styles.model_dump_json())
                conversational_styling_config = ConversationalStylingConfig(
                    **styles_json, expected_outcome_format=None
                )
                self.conversational_styling_config = (
                    conversational_styling_config
                )

            # Generate conversational goldens from scratch or from contexts if available
            if len(contexts) == 0:
                return self.generate_conversational_goldens_from_scratch(
                    num_goldens=len(goldens) * max_goldens_per_golden,
                )
            else:
                return self.generate_conversational_goldens_from_contexts(
                    contexts=contexts,
                    include_expected_outcome=include_expected_outcome,
                    max_goldens_per_context=max_goldens_per_golden,
                )

    async def a_generate_conversational_goldens_from_goldens(
        self,
        goldens: List[ConversationalGolden],
        max_goldens_per_golden: int = 2,
        include_expected_outcome: bool = True,
    ) -> List[ConversationalGolden]:
        # Extract contexts and source files from conversational goldens
        contexts = []
        for golden in goldens:
            if golden.context is None:
                continue
            contexts.append(golden.context)

        # Extract styles from conversational goldens if not already set
        if not self.set_conversational_styling_config:
            example_scenarios = random.sample(
                [golden.scenario for golden in goldens], min(len(goldens), 10)
            )
            styling_prompt = ExtractionTemplate.extract_conversational_structure_from_scenarios(
                example_scenarios
            )
            styles = await self._a_generate_schema(
                styling_prompt, ConversationalPromptStyling, self.model
            )
            styles_json = json.loads(styles.model_dump_json())
            conversational_styling_config = ConversationalStylingConfig(
                **styles_json, expected_outcome_format=None
            )
            self.conversational_styling_config = conversational_styling_config

        # Generate conversational goldens from scratch or from contexts if available
        if len(contexts) == 0:
            return await self.a_generate_conversational_goldens_from_scratch(
                num_goldens=len(goldens) * max_goldens_per_golden,
            )
        else:
            return await self.a_generate_conversational_goldens_from_contexts(
                contexts=contexts,
                include_expected_outcome=include_expected_outcome,
                max_goldens_per_context=max_goldens_per_golden,
            )

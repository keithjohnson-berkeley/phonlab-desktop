"""Builders that wire view models to injected collaborators for tests.

Each builder takes the collaborators as optional keyword arguments, so a test
only names the ones it cares about, e.g.

    view_model = make_document_view_model(save_audio=save_audio)

Anything left out gets a default: use cases that are cheap, pure and the thing
under test are the real ones; use cases that touch disk or run long
computations are mocks (see `support.mocks`).
"""

from collections.abc import Callable
from typing import Any, cast

from support.annotation_repository import SeedableAnnotationRepository
from support.mocks import mock_use_case

from core.annotation.add_tiers import AddTiers
from core.annotation.clear_interval import ClearInterval
from core.annotation.create_label import CreateLabel
from core.annotation.delete_node import DeleteNode
from core.annotation.list_tier_names import ListTierNames
from core.annotation.load_annotation import LoadAnnotation
from core.annotation.replace_in_tier import ReplaceInTier
from core.annotation.repository.in_mem_annotation_repository import (
    InMemAnnotationRepository,
)
from core.annotation.search_tier import SearchTier
from core.annotation.update_label import UpdateLabel
from core.annotation.update_node import UpdateNode
from core.edit_audio.edit_audio import EditAudio
from core.import_metadata.apply_information_sources import ApplyInformationSources
from core.import_metadata.import_metadata import ImportMetadata
from core.import_metadata.information_sources_file import (
    LoadInformationSources,
    SaveInformationSource,
)
from core.import_metadata.match_metadata import MatchMetadata
from core.import_metadata.read_metadata_csv import ReadMetadataCsv
from core.import_words.import_words import ImportWords
from core.import_words.match_words import MatchWords
from core.import_words.save_unmatched_words import SaveUnmatchedWords
from core.import_words.word_source_file import SaveWordSource
from core.inspect_database.inspect_database import ListTables, ReadTable
from core.load_audio.load_audio import LoadAudio
from core.parse_textgrid.parse_textgrid import ParseTextGrid
from core.parse_textgrid.write_textgrid import WriteTextGrid
from core.project.add_project_files import AddProjectFiles
from core.project.rebuild_project import RebuildProject
from core.project_layout.infer_layout import InferLayout
from core.project_layout.project_layout_file import (
    LoadProjectLayout,
    SaveProjectLayout,
)
from core.project_layout.resolve_recordings import ResolveRecordings
from core.project_layout.scan_project_tree import ScanProjectTree
from core.project_layout.suggest_talker_names import SuggestTalkerNames
from core.read_tiers.preview_annotation_table import PreviewAnnotationTable
from core.save_audio.save_audio import SaveAudio
from core.settings.entity.tier_layout import TierLayout
from core.settings.load_display_plan import LoadDisplayPlan
from core.settings.load_tier_layout import LoadTierLayout
from core.settings.save_display_plan import SaveDisplayPlan
from core.settings.save_tier_layout import SaveTierLayout
from core.spectrogram.compute_sgram import ComputeSpectrogram
from core.spectrogram.compute_sgram_mmap import ComputeSpectrogramMmap
from core.track_formants.track_formants import TrackFormants
from core.track_formants.warm_up_formants import WarmUpFormantTracking
from core.transform_audio.filter_audio import FilterAudio
from core.transform_audio.prep_audio import PrepAudio
from phonlab_project.metadata import MetadataTarget
from ui.annotation.annotation_view_model import AnnotationViewModel
from ui.annotation.tier_search_view_model import TierSearchViewModel
from ui.base.dependency_factory import ViewModelFactory
from ui.base.view_model import ViewModel
from ui.database_view.database_view_model import DatabaseViewModel
from ui.document.document_view_model import DocumentViewModel
from ui.main.main_view_model import MainViewModel
from ui.metadata_import.metadata_import_view_model import MetadataImportViewModel
from ui.project_layout.project_layout_view_model import ProjectLayoutViewModel
from ui.spectral_slice.spectral_slice_view_model import SpectralSliceViewModel
from ui.spectrogram.spectrogram_view_model import SpectrogramViewModel
from ui.waveform.audio_wave_view_model import AudioWaveViewModel
from ui.word_import.word_import_view_model import WordImportViewModel


class StubViewModelFactory(ViewModelFactory):
    """Builds child view models from the builders above.

    Pass `overrides` to substitute a view model of a given type, usually a
    `mock_view_model`:

        factory = StubViewModelFactory({AnnotationViewModel: annotation_vm})
    """

    def __init__(
        self,
        overrides: dict[type[ViewModel], ViewModel] | None = None,
        **document_use_cases: Any,  # noqa: ANN401
    ):
        """`document_use_cases` are passed on to `make_document_view_model`
        for any `DocumentViewModel` this factory creates"""
        self.overrides = overrides or {}
        self.document_use_cases = document_use_cases

    def create[T: ViewModel](
        self,
        view_model_type: type[T],
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> T:
        view_model: ViewModel
        if view_model_type in self.overrides:
            view_model = self.overrides[view_model_type]
        elif view_model_type is DocumentViewModel:
            file_stem, dir_path = (*args, None, None)[:2]
            view_model = make_document_view_model(
                self,
                file_stem=kwargs.get("file_stem", file_stem),
                dir_path=kwargs.get("dir_path", dir_path),
                **self.document_use_cases,
            )
        elif view_model_type is SpectrogramViewModel:
            view_model = make_spectrogram_view_model()
        elif view_model_type is AnnotationViewModel:
            view_model = make_annotation_view_model()
        elif view_model_type is TierSearchViewModel:
            view_model = make_tier_search_view_model(*args, **kwargs)
        elif view_model_type is AudioWaveViewModel:
            view_model = AudioWaveViewModel(*args, **kwargs)
        elif view_model_type is MainViewModel:
            view_model = make_main_view_model(*args, **kwargs)
        elif view_model_type is ProjectLayoutViewModel:
            view_model = make_project_layout_view_model(*args, **kwargs)
        elif view_model_type is MetadataImportViewModel:
            view_model = make_metadata_import_view_model(*args, **kwargs)
        elif view_model_type is WordImportViewModel:
            view_model = make_word_import_view_model(*args, **kwargs)
        elif view_model_type is DatabaseViewModel:
            view_model = make_database_view_model(*args, **kwargs)
        elif view_model_type is SpectralSliceViewModel:
            view_model = SpectralSliceViewModel(make_spectrogram_view_model())
        else:
            raise TypeError(f"No stub provided for {view_model_type!s}")
        return cast(T, view_model)


def make_create_label(repository: SeedableAnnotationRepository) -> CreateLabel:
    return CreateLabel(ClearInterval(repository), repository)


def make_annotation_view_model(
    create_label: CreateLabel | None = None,
    update_label: UpdateLabel | None = None,
    update_node: UpdateNode | None = None,
    delete_node: DeleteNode | None = None,
    parse_text_grid: ParseTextGrid | None = None,
    write_text_grid: WriteTextGrid | None = None,
    load_annotation: LoadAnnotation | None = None,
    filestem: str | None = None,
    repository: SeedableAnnotationRepository | None = None,
    add_tiers: AddTiers | None = None,
    list_tier_names: ListTierNames | None = None,
) -> AnnotationViewModel:
    repository = repository or SeedableAnnotationRepository()
    return AnnotationViewModel(
        create_label or make_create_label(repository),
        update_label or UpdateLabel(repository),
        update_node or UpdateNode(repository),
        delete_node or DeleteNode(repository),
        parse_text_grid or ParseTextGrid(repository),
        write_text_grid or WriteTextGrid(),
        load_annotation or LoadAnnotation(repository),
        add_tiers or AddTiers(repository),
        list_tier_names or ListTierNames(repository),
        filestem,
    )


def make_tier_search_view_model(
    dir_path: str | None = None,
    repository: SeedableAnnotationRepository | None = None,
) -> TierSearchViewModel:
    repository = repository or SeedableAnnotationRepository()
    return TierSearchViewModel(
        SearchTier(repository),
        ReplaceInTier(UpdateLabel(repository)),
        is_project=dir_path is not None,
    )


def make_main_view_model(
    repository: SeedableAnnotationRepository | None = None,
    load_display_plan: LoadDisplayPlan | None = None,
    save_display_plan: SaveDisplayPlan | None = None,
    load_tier_layout: LoadTierLayout | None = None,
    save_tier_layout: SaveTierLayout | None = None,
    warm_up_formants: WarmUpFormantTracking | None = None,
    close_project_database: Callable[[str], None] | None = None,
) -> MainViewModel:
    if load_display_plan is None:
        load_display_plan = mock_use_case(LoadDisplayPlan)
        load_display_plan.return_value = None
    if load_tier_layout is None:
        load_tier_layout = mock_use_case(LoadTierLayout)
        load_tier_layout.return_value = TierLayout()
    repository = repository or SeedableAnnotationRepository()
    add_project_files = AddProjectFiles(repository, ParseTextGrid(repository))
    return MainViewModel(
        load_display_plan,
        save_display_plan or mock_use_case(SaveDisplayPlan),
        load_tier_layout,
        save_tier_layout or mock_use_case(SaveTierLayout),
        warm_up_formants or mock_use_case(WarmUpFormantTracking),
        lambda _dir_path: add_project_files,
        lambda _dir_path: RebuildProject(
            repository,
            add_project_files,
            ApplyInformationSources(
                LoadInformationSources(),
                ReadMetadataCsv(),
                MatchMetadata(repository),
                ImportMetadata(repository),
            ),
        ),
        close_project_database or (lambda _dir_path: None),
    )


def make_project_layout_view_model(dir_path: str) -> ProjectLayoutViewModel:
    return ProjectLayoutViewModel(
        dir_path,
        ScanProjectTree(),
        InferLayout(),
        ResolveRecordings(),
        LoadProjectLayout(),
        SaveProjectLayout(),
        SuggestTalkerNames(),
        PreviewAnnotationTable(),
    )


def make_database_view_model(
    dir_path: str, repository: InMemAnnotationRepository | None = None
) -> DatabaseViewModel:
    repository = repository or InMemAnnotationRepository()
    return DatabaseViewModel(ListTables(repository), ReadTable(repository))


def make_metadata_import_view_model(
    dir_path: str,
    csv_path: str,
    repository: InMemAnnotationRepository | None = None,
    target: MetadataTarget | None = None,
) -> MetadataImportViewModel:
    repository = repository or InMemAnnotationRepository()
    return MetadataImportViewModel(
        dir_path,
        csv_path,
        ReadMetadataCsv(),
        MatchMetadata(repository),
        ImportMetadata(repository),
        SaveInformationSource(),
        target,
    )


def make_word_import_view_model(
    dir_path: str,
    csv_path: str,
    repository: InMemAnnotationRepository | None = None,
) -> WordImportViewModel:
    repository = repository or InMemAnnotationRepository()
    return WordImportViewModel(
        dir_path,
        csv_path,
        ReadMetadataCsv(),
        MatchWords(repository),
        ImportWords(repository),
        ListTierNames(repository),
        SaveUnmatchedWords(),
        SaveWordSource(),
    )


def make_spectrogram_view_model(
    track_formants: TrackFormants | None = None,
    prep_audio: PrepAudio | None = None,
    compute_spectrogram: ComputeSpectrogram | None = None,
    compute_spectrogram_mmap: ComputeSpectrogramMmap | None = None,
) -> SpectrogramViewModel:
    return SpectrogramViewModel(
        track_formants or mock_use_case(TrackFormants),
        prep_audio or mock_use_case(PrepAudio),
        compute_spectrogram or mock_use_case(ComputeSpectrogram),
        compute_spectrogram_mmap or mock_use_case(ComputeSpectrogramMmap),
    )


def make_document_view_model(
    view_model_factory: ViewModelFactory | None = None,
    edit_audio: EditAudio | None = None,
    load_audio: LoadAudio | None = None,
    prep_audio: PrepAudio | None = None,
    filter_audio: FilterAudio | None = None,
    save_audio: SaveAudio | None = None,
    file_stem: str | None = None,
    dir_path: str | None = None,
) -> DocumentViewModel:
    return DocumentViewModel(
        view_model_factory or StubViewModelFactory(),
        edit_audio or EditAudio(),
        load_audio or mock_use_case(LoadAudio),
        prep_audio or PrepAudio(),
        filter_audio or FilterAudio(),
        save_audio or mock_use_case(SaveAudio),
        file_stem,
        dir_path,
    )

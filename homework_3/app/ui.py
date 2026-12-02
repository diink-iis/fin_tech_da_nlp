"""Streamlit interface: ask any registered system, compare systems, inspect sources and runs.

Run from homework_3/:  streamlit run app/ui.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402  (installed with streamlit)
import streamlit as st  # noqa: E402

from app.config import runtime_env  # noqa: E402
from app.contracts import QAResponse  # noqa: E402
from app.registry import SPECS, SYSTEM_SPECS, Registry  # noqa: E402
from app.results import list_runs, list_saved, response_from_dict, save_answer  # noqa: E402
from app.view import (PageStore, SourceView, citation_views, error_hint, from_cache,  # noqa: E402
                      retrieved_views, status_of, usage_label)

EXAMPLES = (
    "Что NTSB назвал вероятной причиной происшествия с рейсом US Airways 1549?",
    "Какие факторы привели к выкатыванию самолёта Delta 1086 за пределы полосы в Ла-Гуардии?",
    "Что, по выводам комиссии, стало источником воспламенения в центральном топливном баке TWA 800?",
    "Какие ошибки экипажа UPS 1354 при заходе на посадку в Бирмингеме отметила комиссия?",
    "Какие рекомендации NTSB выпустил по итогам расследования PenAir 3296?",
    "Почему экипаж Ameristar 9363 прервал взлёт и что было обнаружено в руле высоты?",
    # Controls: the corpus has no answer / the premise is false.
    "Сколько стоил билет на рейс US Airways 1549?",
    "Почему экипаж US Airways 1549 вернулся в Ла-Гуардию и благополучно сел на полосу?",
)
MD_SPECIAL = str.maketrans({ch: "\\" + ch for ch in "\\`*_{}[]<>#+-.!|$~"})
PRIMARY_METRICS = {
    "D1": ("exact_match", "D1 · точность"),
    "D2": ("evidence_group_coverage", "D2 · покрытие доказательств"),
    "D3": ("behavior_accuracy", "D3 · реакция"),
    "D4": ("timeline_pair_accuracy", "D4 · порядок пар"),
    "D5": ("cross_case_field_accuracy", "D5 · точность полей"),
}

st.set_page_config(page_title="Чёрный ящик — QA по отчётам NTSB", page_icon="✈️", layout="wide")


@st.cache_resource(show_spinner="Загружаю настройки и реестр систем…")
def get_registry() -> Registry:
    return Registry(env=runtime_env(ROOT))


@st.cache_resource(show_spinner=False)
def get_pages(path: str) -> PageStore:
    return PageStore(Path(path))


def md(text: str) -> str:
    """Show model or PDF text literally: no Markdown, LaTeX or HTML interpretation."""
    return text.translate(MD_SPECIAL).replace("\n", "  \n")


registry = get_registry()
settings = registry.settings
pages = get_pages(str(settings.pages_path))
statuses = {status.system_id: status for status in registry.statuses()}


def system_label(system_id: str) -> str:
    spec, status = SPECS[system_id], statuses[system_id]
    if status.available:
        return spec.label
    return spec.label + (" — только поиск" if status.searchable else " — недоступна")


def system_order(system_id: str) -> tuple[int, str]:
    order = [spec.system_id for spec in SYSTEM_SPECS]
    return (order.index(system_id) if system_id in order else len(order), system_id)


def lookup(chunk_id: str):
    return registry.lookup_chunk(chunk_id)


# --- rendering -----------------------------------------------------------------------------

def render_source(index: int, view: SourceView, *, expanded: bool = False) -> None:
    number = f" ({view.report_number})" if view.report_number else ""
    rank = f" · ранг {view.rank}, {view.stage} {view.score:.3f}" if view.rank is not None else ""
    with st.expander(f"[{index}] {view.title}{number} — {view.page_label}{rank}", expanded=expanded):
        for claim in view.claims:
            st.markdown(f"Подтверждает: «{md(claim)}»")
        if view.urls:
            st.markdown(" · ".join(f"[Открыть PDF, стр. {page}]({url})"
                                   for page, url in zip(view.pages, view.urls)))
        if view.text:
            st.container(border=True).markdown(md(view.text))
        else:
            st.caption("Текст фрагмента недоступен: нет pages.jsonl или чанка в индексе.")


def render_response(response: QAResponse, question: str, *, key: str, saved: bool = False) -> None:
    state, label = status_of(response)
    spec = SPECS.get(response.system_id)
    title = spec.label if spec else response.system_id
    if state == "error":
        st.error(f"{title}: {label} — {response.error.message}")
        hint = error_hint(response)
        if hint:
            st.caption(hint)
    elif state == "abstained":
        st.warning(f"{title}: {label}")
    else:
        st.success(f"{title}: {label}")

    if response.answer:
        st.markdown(md(response.answer))
    if response.structured_answer is not None:
        st.caption("Структурированный ответ")
        st.json(response.structured_answer)

    cols = st.columns(4)
    latency = response.latency_ms
    cols[0].metric("Задержка", f"{latency:.0f} мс" if latency < 1000 else f"{latency / 1000:.1f} с")
    cols[1].metric("Цитат", len(response.citations))
    cols[2].metric("Найдено фрагментов", len(response.retrieved_chunks))
    cols[3].metric("Кэш", "да" if from_cache(response) else "нет")
    st.caption(usage_label(response) + (" (из кэша: токены исходного запроса)" if from_cache(response) else ""))

    sources = citation_views(response, settings, pages, lookup)
    if sources:
        st.subheader("Источники ответа")
        for index, view in enumerate(sources, 1):
            render_source(index, view, expanded=index == 1)
    elif spec and spec.kind == "baseline" and state != "error":
        st.caption("Бейзлайн отвечает без документов, поэтому ссылок на отчёты нет.")
    elif state == "answered":
        st.caption("Ответ без ссылок на фрагменты.")

    if response.retrieved_chunks:
        with st.expander(f"Найденные фрагменты ({len(response.retrieved_chunks)})"):
            for view in retrieved_views(response.retrieved_chunks, settings, pages, lookup):
                render_source(view.rank or 0, view)
    with st.expander("Трасса и версии"):
        st.write({"request_id": response.request_id, "system_id": response.system_id,
                  "corpus_version": response.corpus_version, "index_version": response.index_version})
        st.json(response.trace, expanded=False)

    if not saved and state != "error":
        if st.button("Сохранить как пример для демо", key=f"save-{key}"):
            path = save_answer(response, question, settings.saved_answers_dir, registry.describe())
            st.toast(f"Сохранено: {path.relative_to(settings.root) if path.is_relative_to(settings.root) else path}")


def ask(system_id: str, question: str) -> QAResponse:
    with st.spinner(f"{SPECS[system_id].label}: ищу ответ…"):
        return registry.ask(system_id, question)


def question_form(key: str) -> str | None:
    example = st.selectbox("Пример вопроса", ("—",) + EXAMPLES, key=f"example-{key}")
    if example != "—" and st.session_state.get(f"example-used-{key}") != example:
        st.session_state[f"question-{key}"] = example
        st.session_state[f"example-used-{key}"] = example
    with st.form(f"form-{key}"):
        question = st.text_area("Вопрос", key=f"question-{key}", height=90,
                                placeholder="Например: что комиссия назвала вероятной причиной?")
        submitted = st.form_submit_button("Спросить", type="primary")
    if submitted:
        if not question.strip():
            st.warning("Введите вопрос.")
            return None
        return question.strip()
    return None


# --- sidebar -------------------------------------------------------------------------------

with st.sidebar:
    st.title("✈️ Чёрный ящик")
    st.caption("QA по финальным отчётам NTSB. Вопросы на русском, источники на английском.")
    if settings.manifest_error:
        st.error(settings.manifest_error)
    else:
        st.markdown(f"**Корпус:** {len(settings.documents)} отчётов, {settings.total_pages} стр. PDF")
        st.caption(f"Версия корпуса: `{(settings.corpus_version or '')[:19]}…`")
    st.subheader("Системы")
    for spec in SYSTEM_SPECS:
        status = statuses[spec.system_id]
        st.markdown(f"{'🟢' if status.available else '⚪'} **{spec.code}** {spec.title}")
        if status.reason:
            st.caption(status.reason)
    for module, message in registry.extension_errors.items():
        st.error(message)
    if st.button("Перечитать .env и данные"):
        st.cache_resource.clear()
        st.rerun()


# --- tabs ----------------------------------------------------------------------------------

tab_ask, tab_compare, tab_results, tab_saved, tab_corpus = st.tabs(
    ["Вопрос", "Сравнение систем", "Результаты бенчмарка", "Сохранённые примеры", "О корпусе и системах"])

with tab_ask:
    available = [spec.system_id for spec in SYSTEM_SPECS if statuses[spec.system_id].available
                 or statuses[spec.system_id].searchable]
    default = available[0] if available else SYSTEM_SPECS[0].system_id
    system_id = st.selectbox("Версия ассистента", [spec.system_id for spec in SYSTEM_SPECS],
                             index=[spec.system_id for spec in SYSTEM_SPECS].index(default),
                             format_func=system_label)
    st.caption(SPECS[system_id].description)
    status = statuses[system_id]
    mode = "answer"
    if status.searchable:
        mode = st.radio("Режим", ["answer", "search"], horizontal=True,
                        format_func=lambda m: "Ответ LLM" if m == "answer" else "Только поиск (без LLM)",
                        index=0 if status.available else 1)
    if status.reason and mode == "answer":
        st.info(f"Система сейчас недоступна: {status.reason}")

    question = question_form("ask")
    if question:
        if mode == "search":
            with st.spinner("Ищу фрагменты…"):
                try:
                    hits = registry.search(system_id, question)
                    st.session_state["last_search"] = (system_id, question, hits, None)
                except Exception as exc:  # noqa: BLE001 - show any setup failure in the UI
                    st.session_state["last_search"] = (system_id, question, [], f"{type(exc).__name__}: {exc}")
            st.session_state.pop("last_answer", None)
        else:
            st.session_state["last_answer"] = (question, ask(system_id, question))
            st.session_state.pop("last_search", None)
            st.session_state.setdefault("history", []).insert(0, st.session_state["last_answer"])

    if "last_answer" in st.session_state:
        last_question, response = st.session_state["last_answer"]
        st.markdown(f"**Вопрос:** {md(last_question)}")
        render_response(response, last_question, key="ask")
    if "last_search" in st.session_state:
        search_system, last_question, hits, error = st.session_state["last_search"]
        st.markdown(f"**Поиск {SPECS[search_system].code}:** {md(last_question)}")
        if error:
            st.error(error)
        elif not hits:
            st.warning("Ничего не найдено.")
        for view in retrieved_views(hits, settings, pages, lookup):
            render_source(view.rank or 0, view, expanded=view.rank == 1)

    history = st.session_state.get("history", [])[1:]
    if history:
        with st.expander(f"Предыдущие ответы в этой сессии ({len(history)})"):
            for index, (old_question, old_response) in enumerate(history):
                state, label = status_of(old_response)
                st.markdown(f"**{SPECS[old_response.system_id].code}** · {label} · {md(old_question)}")
                if old_response.answer:
                    st.caption(old_response.answer[:400])

with tab_compare:
    st.caption("Один и тот же вопрос задаётся выбранным системам по очереди.")
    options = [spec.system_id for spec in SYSTEM_SPECS]
    chosen = st.multiselect("Системы", options, format_func=system_label,
                            default=[key for key in options if statuses[key].available])
    question = question_form("compare")
    if question and chosen:
        results = []
        progress = st.progress(0.0)
        for index, key in enumerate(chosen, 1):
            results.append(ask(key, question))
            progress.progress(index / len(chosen))
        progress.empty()
        st.session_state["compare"] = (question, results)
    elif question:
        st.warning("Выберите хотя бы одну систему.")
    if "compare" in st.session_state:
        question, results = st.session_state["compare"]
        st.markdown(f"**Вопрос:** {md(question)}")
        table = [{"Система": SPECS[item.system_id].label, "Статус": status_of(item)[1],
                  "Задержка, с": round(item.latency_ms / 1000, 2),
                  "Токены": item.usage.total_tokens if item.usage else None,
                  "Цитат": len(item.citations),
                  "Ответ": (item.answer or (item.error.message if item.error else ""))[:160]}
                 for item in results]
        st.dataframe(pd.DataFrame(table), hide_index=True)
        for tab, item in zip(st.tabs([SPECS[item.system_id].code for item in results]), results):
            with tab:
                render_response(item, question, key=f"compare-{item.system_id}")

with tab_results:
    runs = list_runs(settings.results_dir)
    if not runs:
        st.info("Прогонов бенчмарка пока нет. Запустите runner участника 2 с адаптером реестра: "
                "`python -m benchmark.runner <датасеты> --systems dense,hybrid_rerank,llm_baseline_1,"
                "llm_baseline_2 --adapter app.benchmark_adapter --out results/benchmark`. "
                "Таблица появится здесь автоматически.")
    else:
        run = runs[st.selectbox("Прогон (run_id)", range(len(runs)),
                                format_func=lambda i: f"{runs[i].run_id}"
                                + (f" · {runs[i].started_at}" if runs[i].started_at else ""))]
        if run.config_error:
            st.warning(run.config_error)
        if run.missing_links:
            st.caption("В конфигурации прогона нет: " + ", ".join(run.missing_links)
                       + ". Без них число в таблице нельзя однозначно связать с версиями.")
        facts = {key: run.config[key] for key in ("commit", "corpus_version", "benchmark_version",
                                                  "index_version", "judge_model") if run.config.get(key)}
        if facts:
            st.write(facts)
        frame = pd.DataFrame(run.rows)
        if {"system_id", "dataset_id"} <= set(frame.columns):
            if "split" in frame.columns and frame["split"].nunique() > 1:
                split = st.selectbox("Выборка", sorted(frame["split"].dropna().unique()),
                                     index=sorted(frame["split"].dropna().unique()).index("test")
                                     if "test" in set(frame["split"]) else 0)
                frame = frame[frame["split"] == split]
            columns = {}
            for dataset, (metric_name, label) in PRIMARY_METRICS.items():
                subset = frame.loc[frame["dataset_id"] == dataset].set_index("system_id")
                if metric_name in subset.columns and not subset.empty:
                    columns[label] = subset[metric_name]
            if columns:
                matrix = pd.DataFrame(columns)
                matrix = matrix.reindex(sorted(matrix.index, key=system_order))
                matrix.index = [SPECS[i].code if i in SPECS else i for i in matrix.index]
                st.subheader("Основные метрики D1–D5")
                st.dataframe(matrix, column_config={
                    column: st.column_config.NumberColumn(format="percent") for column in matrix.columns
                })
                st.caption("Пустая ячейка означает, что метрика неприменима или ещё не рассчитана.")
            metrics = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])
                       and not c.startswith("n_") and c not in ("split",)]
            if metrics:
                metric = st.selectbox("Метрика для сводной таблицы", metrics)
                pivot = frame.pivot_table(index="system_id", columns="dataset_id", values=metric,
                                          aggfunc="first", dropna=False)
                pivot = pivot.reindex(sorted(pivot.index, key=system_order))
                pivot.index = [SPECS[i].label if i in SPECS else i for i in pivot.index]
                st.dataframe(pivot.round(3))
                denominator = f"n_{metric}"
                if denominator in frame.columns:
                    counts = frame.pivot_table(index="system_id", columns="dataset_id", values=denominator,
                                               aggfunc="first", dropna=False)
                    counts = counts.reindex(sorted(counts.index, key=system_order))
                    counts.index = [SPECS[i].code if i in SPECS else i for i in counts.index]
                    st.caption(f"Знаменатель метрики {metric} (число вопросов, где она применима):")
                    st.dataframe(counts)
                st.caption("Пустая ячейка — метрика неприменима (N/A) или система не оценивалась. "
                           "Ошибки систем учтены в n_errors и не считаются отказами.")
        st.subheader("Сводка по системам и датасетам")
        st.dataframe(frame, hide_index=True)
        if run.item_rows:
            with st.expander(f"Оценки по вопросам ({len(run.item_rows)})"):
                st.dataframe(pd.DataFrame(run.item_rows), hide_index=True)
        with st.expander("Конфигурация запуска"):
            st.json(run.config, expanded=False)
            st.caption(f"Папка: {run.path}. Файлы: " + ", ".join(run.files))

with tab_saved:
    saved = list_saved(settings.saved_answers_dir)
    if not saved:
        st.info("Сохранённых примеров нет. Кнопка «Сохранить как пример для демо» под ответом "
                "запишет его сюда на случай сбоя сети на защите.")
    for index, record in enumerate(saved):
        response = response_from_dict(record["response"])
        with st.expander(f"{SPECS.get(response.system_id).code if response.system_id in SPECS else response.system_id}"
                         f" · {record['question'][:90]} · {record['saved_at']}"):
            st.warning(f"Сохранённый пример от {record['saved_at']} — не живой ответ системы.")
            st.markdown(f"**Вопрос:** {md(record['question'])}")
            render_response(response, record["question"], key=f"saved-{index}", saved=True)

with tab_corpus:
    st.subheader("Отчёты корпуса")
    if settings.documents:
        st.dataframe(pd.DataFrame([{
            "doc_id": doc.doc_id, "Происшествие": doc.title, "Отчёт": doc.report_number,
            "Дата происшествия": doc.incident_date, "Дата отчёта": doc.report_date,
            "Страниц PDF": doc.pdf_page_count, "PDF": doc.source_url,
        } for doc in settings.documents.values()]), hide_index=True,
            column_config={"PDF": st.column_config.LinkColumn("PDF")})
        st.caption(f"Всего {settings.total_pages} страниц PDF; страниц в pages.jsonl: {len(pages)}.")
    st.subheader("Системы")
    st.dataframe(pd.DataFrame([{
        "ID": spec.code, "system_id": spec.system_id, "Алгоритм": spec.description,
        "Этап": "обязательный" if spec.required else "дополнительный",
        "Статус": "готова" if statuses[spec.system_id].available else (statuses[spec.system_id].reason or ""),
    } for spec in SYSTEM_SPECS]), hide_index=True)
    st.subheader("Настройки")
    st.json(registry.describe())

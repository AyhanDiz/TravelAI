from __future__ import annotations

import html
import json
import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.request_agent import parse_travel_request
from app.models.preference_source import PreferenceSource
from app.models.travel_request import TravelRequest
from app.orchestrator import TravelPlanResult, build_travel_plan
from app.rag.user_memory import create_user_profile, list_user_ids, load_user_profile
from app.services.interest_taxonomy import ALLOWED_INTERESTS
from app.services.serialization import itinerary_to_dict, validation_to_dict
from app.tools.gmail_tool import (
    GmailIntegrationError,
    build_gmail_preference_source,
    gmail_credentials_available,
    gmail_user_connected,
    save_gmail_credentials,
)
from app.tools.openai_runtime import fast_planning_enabled

try:
    from app.tools.gmail_tool import disconnect_gmail_user
except ImportError:  # pragma: no cover - fallback for stale runtime reloads
    disconnect_gmail_user = None


APP_TITLE = "TravelAI"
APP_SUBTITLE = "Planung, Verlauf und Technik in einer Oberfläche"

DEFAULT_USER_ID = "demo_user_1"
DEFAULT_DESTINATION = "Barcelona"
DEFAULT_DAYS = 3
DEFAULT_BUDGET = 350.0
DEFAULT_REQUEST = "3 Tage, Essen, Kultur und lokale Orte."
DEFAULT_STYLE = "balanced"
DEFAULT_BUDGET_PREF = "medium"

STYLE_CHOICES = [
    ("Ausgewogen", "balanced"),
    ("Entspannt", "relaxed"),
    ("Abenteuer", "adventure"),
    ("Luxus", "luxury"),
    ("Günstig", "budget"),
]
BUDGET_CHOICES = [
    ("Niedrig", "low"),
    ("Mittel", "medium"),
    ("Hoch", "high"),
]
DESTINATION_SCOPE_CHOICES = [
    ("Stadt", "city"),
    ("Land", "country"),
    ("Region", "region"),
    ("Offen", "open"),
]
AVOID_OPTIONS = [
    "Essen",
    "Restaurants",
    "Cafés",
    "Museen",
    "Nachtleben",
    "Clubs",
    "Shopping",
    "Touristenfallen",
    "Strenge Zeitplaene",
    "Vollere Orte",
]

INTEREST_CHOICES = [
    ("Essen", "food"),
    ("Streetfood", "street food"),
    ("Gaming", "gaming"),
    ("Anime", "anime"),
    ("Kultur", "culture"),
    ("Geschichte", "history"),
    ("Lokale Orte", "local spots"),
    ("Geheimtipps", "hidden gems"),
    ("Nachtleben", "nightlife"),
    ("Natur", "nature"),
    ("Sport", "sport"),
    ("Shopping", "shopping"),
    ("Technik", "technology"),
    ("Fotografie", "photography"),
    ("Architektur", "architecture"),
    ("Luxus", "luxury"),
    ("Abenteuer", "adventure"),
]

MAIN_VIEW_OPTIONS = ["KI", "Reiseplan", "Technik"]


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="T", layout="wide", initial_sidebar_state="expanded")
    _apply_styles()
    _init_state()
    _sync_runtime_env()

    user_id = st.session_state.user_id

    current_profile = load_user_profile(user_id)
    existing_users = list_user_ids()

    sidebar_state = _render_sidebar(current_profile, existing_users)
    if st.session_state.get("profile_create_open"):
        _render_profile_create_dialog()

    st.markdown(
        f"""
        <div class="app-shell">
          <div class="app-header">
            <div>
              <div class="eyebrow">{APP_TITLE}</div>
              <h1>Reiseplaner</h1>
              <p>{APP_SUBTITLE}</p>
            </div>
            <div class="header-badges">
              {_pill("OpenAI", "accent")}
              {_pill("Fast" if fast_planning_enabled() else "Full", "success" if fast_planning_enabled() else "muted")}
              {_pill(st.session_state.user_id, "muted")}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    last_result = st.session_state.get("last_result")
    last_inputs = st.session_state.get("last_inputs", {})

    pending_view = st.session_state.pop("pending_main_view", None)
    if pending_view:
        st.session_state.main_view = pending_view

    selected_view = st.segmented_control(
        "Ansicht",
        options=MAIN_VIEW_OPTIONS,
        key="main_view",
    )
    if selected_view == "KI":
        _render_ai_tab(current_profile, sidebar_state, last_result, last_inputs)
    elif selected_view == "Reiseplan":
        _render_reiseplan_tab(last_result)
    else:
        _render_tech_tab(last_result, last_inputs, current_profile, sidebar_state)


def _render_sidebar(profile, existing_users: list[str]) -> dict[str, Any]:
    st.sidebar.markdown(
        f"<div style='font-size:1.45rem;font-weight:800;line-height:1.1;margin:0 0 0.2rem 0;color:#d9e7fb;'>Herzlich Willkommen</div>"
        f"<div style='font-size:1.45rem;font-weight:800;line-height:1.1;margin:0 0 0.95rem 0;'>{html.escape(st.session_state.user_id)}</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    profile_options = sorted(existing_users)
    if profile_options:
        selected_user = st.sidebar.selectbox(
            "Gespeicherte Profile",
            profile_options,
            index=_index_for(profile_options, st.session_state.user_id),
            key="saved_profile_select",
        )
        if selected_user != st.session_state.user_id:
            st.session_state.user_id = selected_user
            st.rerun()
    else:
        st.sidebar.caption("Keine gespeicherten Profile vorhanden.")

    if st.sidebar.button("Neues Profil anlegen", width="stretch"):
        st.session_state.profile_create_open = True
        st.rerun()

    fast_mode = st.sidebar.toggle(
        "Schnellmodus",
        value=fast_planning_enabled(),
        key="fast_mode_toggle",
    )
    os.environ["AI_PROVIDER"] = "openai"
    os.environ["TRAVEL_FAST_PLANNING"] = "true" if fast_mode else "false"

    st.sidebar.divider()
    st.sidebar.markdown("### Profil")
    with st.sidebar.expander(f"Interessen ({len(profile.interests)})", expanded=False):
        if profile.interests:
            st.markdown(_render_tags(_display_interests(profile.interests[:12]), kind="accent"), unsafe_allow_html=True)
        else:
            st.caption("Keine Interessen gespeichert.")
    with st.sidebar.expander(f"Desinteressen ({len(profile.avoid)})", expanded=False):
        if profile.avoid:
            st.markdown(_render_tags(profile.avoid[:12], kind="muted"), unsafe_allow_html=True)
        else:
            st.caption("Keine Desinteressen gespeichert.")
    with st.sidebar.expander(f"Ziele ({len(profile.past_destinations)})", expanded=False):
        if profile.past_destinations:
            st.markdown(_render_tags(profile.past_destinations[:12], kind="muted"), unsafe_allow_html=True)
        else:
            st.caption("Keine Ziele gespeichert.")

    st.sidebar.divider()
    st.sidebar.markdown("### Gmail")
    gmail_connected = gmail_user_connected(st.session_state.user_id)
    gmail_status = "verbunden" if gmail_connected else "nicht verbunden"
    st.sidebar.caption(
        f"Credentials: {'ok' if gmail_credentials_available() else 'fehlt'}"
    )
    st.sidebar.markdown(
        f"<div style='margin:0.15rem 0 0.5rem 0;color:#d9e7fb;font-size:0.92rem;'>Gmail-Verbindung: <strong>{gmail_status}</strong></div>",
        unsafe_allow_html=True,
    )
    gmail_sources = st.session_state.get("gmail_sources", [])
    gmail_messages = st.session_state.get("gmail_messages", [])

    with st.sidebar.expander("OAuth"):
        creds_file = st.file_uploader("Credentials JSON", type=["json"], key="gmail_creds_file")
        if creds_file and st.button("Credentials speichern", width="stretch", key="save_gmail_creds"):
            try:
                path = save_gmail_credentials(creds_file.getvalue())
                st.success(f"Gespeichert: {path}")
            except GmailIntegrationError as exc:
                st.error(str(exc))

        gmail_max_messages = st.number_input(
            "Max Nachrichten",
            min_value=5,
            max_value=50,
            value=int(st.session_state.get("gmail_max_messages", 20)),
            step=5,
            key="gmail_max_messages_input",
        )
        gmail_lookback_days = st.number_input(
            "Lookback Tage",
            min_value=7,
            max_value=3650,
            value=int(st.session_state.get("gmail_lookback_days", 365)),
            step=7,
            key="gmail_lookback_days_input",
        )
        st.session_state.gmail_max_messages = int(gmail_max_messages)
        st.session_state.gmail_lookback_days = int(gmail_lookback_days)
        if st.button("Gmail laden", width="stretch", key="load_gmail_button"):
            try:
                sources, messages = build_gmail_preference_source(
                    st.session_state.user_id,
                    max_messages=int(gmail_max_messages),
                    lookback_days=int(gmail_lookback_days),
                )
                st.session_state.gmail_sources = sources
                st.session_state.gmail_messages = messages
                st.success(f"{len(messages)} Nachricht(en), {len(sources)} Quelle(n)")
                st.rerun()
            except GmailIntegrationError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Gmail Fehler: {exc}")

        if gmail_connected:
            if st.button("Gmail trennen", width="stretch", key="disconnect_gmail_button"):
                try:
                    disconnected = _disconnect_gmail(st.session_state.user_id)
                    st.session_state.gmail_sources = []
                    st.session_state.gmail_messages = []
                    if disconnected:
                        st.success("Gmail-Verbindung getrennt.")
                    else:
                        st.info("Es war keine aktive Verbindung vorhanden.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gmail trennen fehlgeschlagen: {exc}")
        else:
            if st.button("Gmail verbinden", width="stretch", key="connect_gmail_button"):
                try:
                    from app.tools.gmail_tool import connect_gmail_user

                    connect_gmail_user(st.session_state.user_id)
                    st.success("Gmail-Verbindung hergestellt.")
                    st.rerun()
                except GmailIntegrationError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Gmail verbinden fehlgeschlagen: {exc}")

    st.sidebar.divider()
    st.sidebar.markdown("### Quellen")
    uploaded_sources = st.sidebar.file_uploader(
        "Quellen hochladen",
        type=["txt", "md", "json"],
        accept_multiple_files=True,
        key="source_uploads",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Debug")
    if st.sidebar.button("Letztes Ergebnis löschen", width="stretch", key="clear_result_button"):
        st.session_state.last_result = None
        st.session_state.last_inputs = {}
        st.session_state.last_error = ""
        st.rerun()

    if gmail_sources:
        st.sidebar.caption(f"Gmail-Quellen: {len(gmail_sources)}")
    if gmail_messages:
        preview = ", ".join(message.subject for message in gmail_messages[:3] if getattr(message, "subject", "").strip())
        if preview:
            st.sidebar.caption(preview)

    return {
        "fast_mode": fast_mode,
        "uploaded_sources": uploaded_sources or [],
        "gmail_sources": gmail_sources,
        "gmail_messages": gmail_messages,
    }


@st.dialog("Neues Profil anlegen")
def _render_profile_create_dialog() -> None:
    st.caption("Gib den Namen des neuen Profils ein.")
    profile_name = st.text_input(
        "Name",
        value=st.session_state.get("profile_create_name", ""),
        key="profile_create_name_input",
    )
    st.session_state.profile_create_name = profile_name

    col_create, col_cancel = st.columns(2)
    with col_create:
        if st.button("Anlegen", type="primary", width="stretch", key="profile_create_confirm"):
            user_id = _safe_user_id(profile_name)
            create_user_profile(user_id)
            st.session_state.user_id = user_id
            st.session_state.saved_profile_select = user_id
            st.session_state.profile_create_open = False
            st.session_state.profile_create_name = ""
            st.rerun()
    with col_cancel:
        if st.button("Abbrechen", width="stretch", key="profile_create_cancel"):
            st.session_state.profile_create_open = False
            st.session_state.profile_create_name = ""
            st.rerun()


def _render_ai_tab(profile, sidebar_state: dict[str, Any], last_result: TravelPlanResult | None, last_inputs: dict[str, Any]) -> None:
    st.markdown("### Eingabe")
    needs_destination_recommendation = st.toggle(
        "Reiseziel empfehlen lassen",
        value=bool(
            st.session_state.get(
                "needs_destination_recommendation_toggle",
                last_inputs.get("needs_destination_recommendation", False),
            )
        ),
        key="needs_destination_recommendation_toggle",
    )
    with st.form("travel_plan_form", border=False, clear_on_submit=False):
        input_tabs = st.tabs(["Bausteine", "Freitext"])
        with input_tabs[0]:
            col_a, col_b, col_c = st.columns([2.1, 1, 1])
            with col_a:
                if needs_destination_recommendation:
                    st.info("Wir empfehlen Ihnen einen Zielort.")
                    destination = ""
                    destination_reasoning = st.text_area(
                        "Geben Sie optional Beschreibungen für Ihr Traumziel",
                        value=last_inputs.get("destination_reasoning", ""),
                        placeholder="z. B. warme Küste, viele kleine Cafés, gute Museen und wenig Trubel",
                        height=96,
                    )
                else:
                    destination_reasoning = ""
                    destination = st.text_input(
                        "Reiseziel",
                        value=last_inputs.get("destination", ""),
                        placeholder=DEFAULT_DESTINATION,
                    )
            with col_b:
                days = st.number_input(
                    "Tage",
                    min_value=1,
                    max_value=14,
                    value=int(last_inputs.get("days", DEFAULT_DAYS)),
                    step=1,
                )
            with col_c:
                budget = st.number_input(
                    "Budget",
                    min_value=0.0,
                    max_value=100_000.0,
                    value=float(last_inputs.get("budget", DEFAULT_BUDGET)),
                    step=50.0,
                )

            col_d, col_e, col_f = st.columns([1.2, 1.2, 1.4])
            with col_d:
                travel_style_label = st.selectbox(
                    "Reisestil",
                    [label for label, _ in STYLE_CHOICES],
                    index=_index_for(
                        [label for label, _ in STYLE_CHOICES],
                        _choice_label(last_inputs.get("travel_style", profile.travel_style or DEFAULT_STYLE), STYLE_CHOICES),
                    ),
                )
            with col_e:
                budget_preference_label = st.selectbox(
                    "Budget",
                    [label for label, _ in BUDGET_CHOICES],
                    index=_index_for(
                        [label for label, _ in BUDGET_CHOICES],
                        _choice_label(last_inputs.get("budget_preference", profile.budget_preference or DEFAULT_BUDGET_PREF), BUDGET_CHOICES),
                    ),
                )
            with col_f:
                destination_scope_label = st.selectbox(
                    "Zielart",
                    [label for label, _ in DESTINATION_SCOPE_CHOICES],
                    index=_index_for(
                        [label for label, _ in DESTINATION_SCOPE_CHOICES],
                        _choice_label(last_inputs.get("destination_scope", "city"), DESTINATION_SCOPE_CHOICES),
                    ),
                )

            interests = st.multiselect(
                "Interessen",
                options=[label for label, _ in INTEREST_CHOICES],
                placeholder="Wähle Optionen",
                default=_display_interests(last_inputs.get("interests", profile.interests)),
            )
            additional_interests_text = st.text_input(
                "Weitere Interessen",
                value=last_inputs.get("additional_interests_text", ""),
                placeholder="z. B. Aussicht, Sushi, Museum",
            )
            avoid = st.multiselect(
                "Desinteressen",
                options=AVOID_OPTIONS,
                placeholder="Wähle Optionen",
                default=_choice_labels(last_inputs.get("avoid", profile.avoid), [(label, label) for label in AVOID_OPTIONS]),
            )
            additional_avoid_text = st.text_input(
                "Weitere Desinteressen",
                value=last_inputs.get("additional_avoid_text", ""),
                placeholder="z. B. Warteschlangen, Fast Food, Touristenfallen",
            )

            request_text = ""
            revision_text = ""
        with input_tabs[1]:
            request_text = st.text_area(
                "Freitext",
                value=last_inputs.get("request_text", ""),
                placeholder=DEFAULT_REQUEST,
                height=110,
            )
            revision_text = st.text_area(
                "Anpassung",
                value=last_inputs.get("revision_text", ""),
                placeholder="z. B. entspannter, mehr Kultur, weniger Budgetdruck",
                height=80,
            )
        run_plan = st.form_submit_button("Reiseplan erstellen", width="stretch")

    if run_plan:
        briefing = _compose_briefing(request_text, revision_text)
        travel_style = _choice_value(travel_style_label, STYLE_CHOICES)
        budget_preference = _choice_value(budget_preference_label, BUDGET_CHOICES)
        destination_scope = _choice_value(destination_scope_label, DESTINATION_SCOPE_CHOICES)
        interest_values = _choice_values(interests, INTEREST_CHOICES)
        avoid_values = _choice_values(avoid, [(label, label) for label in AVOID_OPTIONS])
        fallback_request = TravelRequest(
            destination=destination,
            destination_scope=destination_scope,
            needs_destination_recommendation=needs_destination_recommendation,
            destination_reasoning=destination_reasoning,
            duration_days=int(days),
            budget=float(budget),
            interests=list(interest_values),
            must_have=_parse_csv_input(additional_interests_text),
            avoid=[*avoid_values, *_parse_csv_input(additional_avoid_text)],
            travel_style=travel_style,
        )
        parsed_request = parse_travel_request(briefing, fallback_request)
        effective_destination = destination.strip() or parsed_request.destination.strip()
        if not (needs_destination_recommendation or parsed_request.needs_destination_recommendation):
            effective_destination = effective_destination or DEFAULT_DESTINATION
        effective_interests = _merge_unique(list(interest_values), parsed_request.interests)
        effective_avoid = _merge_unique(avoid_values, _parse_csv_input(additional_avoid_text), parsed_request.avoid)
        effective_must_have = _merge_unique(_parse_csv_input(additional_interests_text), parsed_request.must_have)
        effective_scope = parsed_request.destination_scope if parsed_request.destination_scope else destination_scope
        effective_destination_reasoning = destination_reasoning.strip() or parsed_request.destination_reasoning.strip()

        uploaded_sources = _uploaded_sources_from_files(sidebar_state.get("uploaded_sources") or [])
        gmail_sources = sidebar_state.get("gmail_sources") or []
        preference_sources = [*uploaded_sources, *gmail_sources]

        progress = st.progress(0.0, text="Starte")
        status = st.empty()

        def _progress_callback(value: float, message: str) -> None:
            progress.progress(max(0.0, min(1.0, value)), text=message)
            status.caption(message)

        st.session_state.last_inputs = {
            "destination": effective_destination,
            "days": int(days),
            "budget": float(budget),
            "request_text": request_text,
            "revision_text": revision_text,
            "travel_style": travel_style,
            "budget_preference": budget_preference,
            "destination_scope": effective_scope,
            "needs_destination_recommendation": needs_destination_recommendation or parsed_request.needs_destination_recommendation,
            "destination_reasoning": effective_destination_reasoning,
            "interests": effective_interests,
            "avoid": effective_avoid,
            "additional_interests_text": additional_interests_text,
            "additional_avoid_text": additional_avoid_text,
        }
        st.session_state.parsed_request = _request_to_dict(parsed_request)
        st.session_state.preference_sources = [_source_to_dict(source) for source in preference_sources]

        try:
            with st.spinner("Reiseplan wird gebaut"):
                result = build_travel_plan(
                    user_id=st.session_state.user_id,
                    destination=effective_destination,
                    days=int(days),
                    budget=float(budget),
                    manual_interests=effective_interests,
                    travel_style=travel_style,
                    budget_preference=budget_preference,
                    destination_reasoning=effective_destination_reasoning,
                    feedback=None,
                    preference_sources=preference_sources,
                    manual_avoid=effective_avoid,
                    destination_scope=effective_scope,
                    needs_destination_recommendation=bool(
                        needs_destination_recommendation or parsed_request.needs_destination_recommendation
                    ),
                    must_have=effective_must_have,
                    progress_callback=_progress_callback,
                )
            st.session_state.last_result = result
            last_result = result
            st.session_state.last_error = ""
            progress.progress(1.0, text="Fertig")
            status.caption("Fertig")
            st.success("Reiseplan erstellt")
            st.session_state.pending_main_view = "Reiseplan"
            st.rerun()
        except Exception as exc:
            st.session_state.last_error = str(exc)
            st.error(f"Planung fehlgeschlagen: {exc}")

    last_error = st.session_state.get("last_error", "")
    if last_error:
        st.error(last_error)

    if last_result is None:
        _render_empty_ai_state(profile, sidebar_state)
        return

    _render_ai_summary_points(last_result)


def _render_empty_ai_state(profile, sidebar_state: dict[str, Any]) -> None:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Profil", profile.user_id)
    with col2:
        st.metric("Interessen", len(profile.interests))
    with col3:
        st.metric("Quellen", len(sidebar_state.get("uploaded_sources") or []) + len(sidebar_state.get("gmail_sources") or []))
    with col4:
        st.metric("Provider", "OpenAI")

    st.markdown(_info_panel("Noch kein Plan erzeugt", "Die Eingabemaske oben steuert den nächsten Lauf."), unsafe_allow_html=True)


def _render_ai_summary_points(result: TravelPlanResult) -> None:
    summary_points = _build_ai_summary_points(result)
    st.markdown("### Kurzfassung")
    if summary_points:
        st.markdown(_bullets_panel("Wichtigste Punkte", summary_points), unsafe_allow_html=True)
    else:
        st.markdown(
            _info_panel(
                "Wichtigste Punkte",
                f"Reiseplan für {result.itinerary.destination} mit {len(result.itinerary.days)} Tagen wurde erstellt.",
            ),
            unsafe_allow_html=True,
        )


def _build_ai_summary_points(result: TravelPlanResult) -> list[str]:
    itinerary = result.itinerary
    validation = result.validation
    explanation = result.explanation or {}
    points: list[str] = []

    destination = itinerary.destination.strip()
    if destination:
        points.append(f"Ziel: {destination}")

    points.append(f"Dauer: {len(itinerary.days)} Tage")

    if itinerary.days:
        first_day = itinerary.days[0]
        first_names = [activity.name for activity in first_day.activities[:3] if activity.name]
        if first_names:
            points.append(f"Start mit: {', '.join(first_names)}")

    if explanation.get("summary"):
        points.append(_truncate(str(explanation["summary"]), 160))

    if result.optimized:
        points.append("Plan wurde optimiert.")
    else:
        points.append("Plan wurde direkt erstellt.")

    if validation.ok:
        points.append("Keine kritischen Validierungsprobleme.")
    else:
        issue_count = len(validation.issues)
        points.append(f"{issue_count} Hinweis(e) aus der Validierung.")

    return points[:5]


def _render_result_summary(result: TravelPlanResult) -> None:
    itinerary = result.itinerary
    validation = result.validation
    activity_count = sum(len(day.activities) for day in itinerary.days)
    issue_count = len(validation.issues)
    memory_count = len(result.memory_context)
    total_cost = getattr(itinerary, "total_cost", 0.0)
    cost_report = result.cost_report or {}

    st.markdown("### Ergebnis")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Tage", len(itinerary.days))
    with col2:
        st.metric("Aktivitäten", activity_count)
    with col3:
        st.metric("Status", "ok" if validation.ok else "Prüfen")
    with col4:
        st.metric("Kosten", _format_currency(total_cost, itinerary.currency))
    with col5:
        st.metric("Memory", memory_count)

    badges = [
        _pill(itinerary.destination, "accent"),
        _pill("optimiert" if result.optimized else "ohne Optimierung", "success" if result.optimized else "muted"),
        _pill(f"{issue_count} Issues" if issue_count else "clean", "warn" if issue_count else "success"),
    ]
    if cost_report.get("estimated_total_usd") is not None:
        badges.append(_pill(f"${cost_report['estimated_total_usd']:.2f} est.", "muted"))
    st.markdown(_render_tags(badges, raw_html=True), unsafe_allow_html=True)


def _render_itinerary_block(result: TravelPlanResult) -> None:
    st.markdown("### Reiseplan")
    for day in result.itinerary.days:
        with st.expander(f"Tag {day.day}", expanded=day.day == 1):
            if day.activities:
                st.markdown(f"**Tagesfokus:** {day.activities[0].category if day.activities else 'Reiseziel'}")
                for index, activity in enumerate(day.activities, start=1):
                    detail_parts = []
                    if activity.duration_hours:
                        detail_parts.append(_format_hours(activity.duration_hours))
                    if activity.cost:
                        detail_parts.append(_format_currency(activity.cost, result.itinerary.currency))
                    detail_text = " · ".join(detail_parts)
                    st.markdown(f"{index}. **{activity.name}**")
                    if activity.description:
                        st.caption(activity.description)
                    if detail_text:
                        st.caption(detail_text)
            else:
                st.caption("Keine Aktivitäten geplant.")

            if day.notes:
                st.markdown("**Hinweise:**")
                st.markdown(_bullet_list(day.notes))


def _render_explanation_block(result: TravelPlanResult) -> None:
    explanation = result.explanation or {}
    st.markdown("### Einordnung")
    st.write(str(explanation.get("summary") or ""))

    col1, col2 = st.columns(2)
    with col1:
        reasoning = explanation.get("preference_reasoning") or []
        if reasoning:
            st.markdown("#### Gründe")
            st.markdown(_bullet_list(reasoning))
    with col2:
        sources = explanation.get("data_sources") or []
        if sources:
            st.markdown("#### Datenquellen")
            st.markdown(_bullet_list(sources))

    if explanation.get("validation_result"):
        st.info(str(explanation.get("validation_result")))
    if explanation.get("optimization_result"):
        st.caption(str(explanation.get("optimization_result")))
    caveats = explanation.get("caveats") or []
    if caveats:
        st.warning(" | ".join(str(item) for item in caveats if str(item).strip()))


def _render_reiseplan_tab(result: TravelPlanResult | None) -> None:
    st.markdown("### Reiseplan")
    if not result:
        st.markdown(_info_panel("Noch kein Reiseplan vorhanden.", "Nach dem ersten Lauf erscheinen hier Plan, Ablauf und Details."), unsafe_allow_html=True)
        return

    itinerary = result.itinerary
    summary = (result.explanation or {}).get("summary") or ""
    destination_title = itinerary.destination or "Ihr Reiseziel"
    intro = summary if summary else f"Ein Reiseplan für {destination_title} mit {len(itinerary.days)} Tagen ist erstellt."
    st.markdown(
        _info_panel(
            f"Reise nach {destination_title}",
            intro,
        ),
        unsafe_allow_html=True,
    )
    points = _build_reiseplan_highlights(result)
    if points:
        st.markdown("#### Highlights")
        st.markdown(_bullet_list(points))
    st.divider()
    _render_itinerary_block(result)
    st.divider()
    if result.itinerary.days:
        st.markdown("#### So liest sich der Plan")
        st.markdown(
            _bullet_list(
                [
                    "Der Plan ist nach Tagen geordnet und auf schnelle Orientierung ausgelegt.",
                    "Jeder Tag zeigt die wichtigsten Stationen in sinnvoller Reihenfolge.",
                    "Hinweise pro Tag fassen Besonderheiten und Empfehlungen kurz zusammen.",
                ]
            )
        )


def _build_reiseplan_highlights(result: TravelPlanResult) -> list[str]:
    itinerary = result.itinerary
    points: list[str] = []
    total_days = len(itinerary.days)
    total_cost = getattr(itinerary, "total_cost", 0.0)
    points.append(f"{total_days} Tage im Ziel {itinerary.destination}")
    if total_cost:
        points.append(f"Gesamtkosten im Plan: { _format_currency(total_cost, itinerary.currency) }")
    if result.optimized:
        points.append("Der Ablauf wurde auf Qualität und Budget abgestimmt.")
    if itinerary.days:
        top_categories = []
        for day in itinerary.days[:2]:
            for activity in day.activities[:2]:
                if activity.category and activity.category not in top_categories:
                    top_categories.append(activity.category)
        if top_categories:
            points.append(f"Schwerpunkte: {', '.join(top_categories[:4])}")
    return points[:4]


def _render_tech_tab(
    result: TravelPlanResult | None,
    last_inputs: dict[str, Any],
    profile,
    sidebar_state: dict[str, Any],
) -> None:
    st.markdown("### Technik")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("AI Provider", "OpenAI")
    with col2:
        st.metric("Fast", "an" if sidebar_state["fast_mode"] else "aus")
    with col3:
        st.metric("Profil", profile.user_id)

    payload = {
        "environment": {
            "AI_PROVIDER": os.getenv("AI_PROVIDER", ""),
            "TRAVEL_FAST_PLANNING": os.getenv("TRAVEL_FAST_PLANNING", ""),
            "OPENAI_API_KEY": bool(os.getenv("OPENAI_API_KEY")),
            "GOOGLE_PLACES_API_KEY": bool(os.getenv("GOOGLE_PLACES_API_KEY")),
            "WEATHER_API_KEY": bool(os.getenv("WEATHER_API_KEY")),
            "GMAIL_CREDENTIALS_FILE": os.getenv("GMAIL_CREDENTIALS_FILE", ""),
        },
        "last_inputs": last_inputs,
        "profile": _profile_to_dict(profile),
        "preference_sources": st.session_state.get("preference_sources", []),
        "gmail_sources": [_source_to_dict(source) for source in (sidebar_state.get("gmail_sources") or [])],
        "uploaded_sources": [_source_to_dict(source) for source in _uploaded_sources_from_files(sidebar_state.get("uploaded_sources") or [])],
    }
    if result:
        payload["result"] = _result_to_dict(result)
        payload["request"] = st.session_state.get("parsed_request", {})

    st.download_button(
        "JSON export",
        data=json.dumps(payload, ensure_ascii=False, indent=2),
        file_name="travelai_debug.json",
        mime="application/json",
        width="stretch",
    )

    with st.expander("Umgebung", expanded=True):
        st.json(payload["environment"])

    with st.expander("Zielermittlung", expanded=True):
        if payload.get("result") and payload["result"].get("destination_decision"):
            summary = payload["result"]["destination_decision"].get("summary", "")
            if summary:
                st.caption(str(summary))
        else:
            st.caption("Hier wird nachvollziehbar, wie der Zielwunsch in einen konkreten Ort übersetzt wird.")
        destination_tech = {
            "eingabe": {
                "reiseziel": payload.get("last_inputs", {}).get("destination", ""),
                "zielbeschreibung": payload.get("last_inputs", {}).get("destination_reasoning", ""),
                "reiseziel_empfehlen": payload.get("last_inputs", {}).get("needs_destination_recommendation", False),
                "zielart": payload.get("last_inputs", {}).get("destination_scope", ""),
            },
            "parsing": payload.get("request", {}),
        }
        if payload.get("result"):
            destination_tech["entscheidung"] = payload["result"].get("destination_decision", {})
            destination_tech["workflow"] = payload["result"].get("workflow_steps", [])[:4]
        st.json(destination_tech)

    with st.expander("Profile", expanded=False):
        st.json(payload["profile"])

    with st.expander("Eingaben", expanded=False):
        st.json(last_inputs)

    with st.expander("Quellen", expanded=False):
        st.json(
            {
                "uploaded": payload["uploaded_sources"],
                "gmail": payload["gmail_sources"],
                "memory": payload.get("preference_sources", []),
            }
        )

    if result:
        with st.expander("Plan Ablauf", expanded=False):
            for index, step in enumerate(result.workflow_steps, start=1):
                st.markdown(f"{index}. {step}")
        with st.expander("Qualitaetspruefung", expanded=False):
            _render_dict_summary(result.agentic_tool_workflow)
            _render_dict_summary(result.agentic_quality_review)
        with st.expander("Validierung", expanded=False):
            issues = result.validation.issues
            if issues:
                for issue in issues[:12]:
                    severity = str(issue.severity or "warning").lower()
                    label = "error" if severity == "error" else "warn"
                    st.markdown(
                        f"{_pill(severity.upper(), label)} {html.escape(issue.message)}",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Keine offenen Issues.")
        with st.expander("Kosten", expanded=False):
            _render_cost_breakdown(result.cost_report)
        with st.expander("Activity Evaluation", expanded=False):
            st.json(result.activity_evaluation or {})
        with st.expander("Memory Kontext", expanded=False):
            if result.memory_context:
                for source in result.memory_context:
                    st.markdown(f"- **{source.name}** ({source.source_type})")
                    if source.text:
                        st.caption(_truncate(source.text, 280))
            else:
                st.caption("Keine Daten.")
        with st.expander("Request", expanded=False):
            st.json(payload.get("request", {}))
        with st.expander("Itinerary", expanded=False):
            st.json(itinerary_to_dict(result.itinerary))
        with st.expander("Validation", expanded=False):
            st.json(validation_to_dict(result.validation))
        with st.expander("Weather", expanded=False):
            st.json(result.weather)
        with st.expander("Costs", expanded=False):
            st.json(result.cost_report)
        with st.expander("Agentic", expanded=False):
            st.json(
                {
                    "tool_workflow": result.agentic_tool_workflow,
                    "quality_review": result.agentic_quality_review,
                    "activity_evaluation": result.activity_evaluation,
                }
            )


def _render_dict_summary(value: Any) -> None:
    if not isinstance(value, dict) or not value:
        st.caption("Keine Daten.")
        return
    summary = value.get("summary")
    if summary:
        st.write(str(summary))
    for key in ("tool_decision", "validation_assessment", "budget_assessment"):
        if value.get(key):
            st.caption(f"{key}: {value.get(key)}")
    for key in ("planning_guidance", "risks", "improvements"):
        items = value.get(key) or []
        if items:
            st.markdown(_bullet_list(items))
    tool_calls = value.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        st.caption(f"Tool calls: {len(tool_calls)}")


def _render_cost_breakdown(cost_report: dict) -> None:
    if not isinstance(cost_report, dict) or not cost_report:
        st.caption("Keine Kostendaten.")
        return
    total = cost_report.get("estimated_total_usd")
    if total is not None:
        st.metric("Gesamt", f"${float(total):.2f}")
    by_provider = cost_report.get("by_provider") or {}
    if by_provider:
        st.markdown("**Provider**")
        st.dataframe(
            [{"Provider": key, "USD": value} for key, value in by_provider.items()],
            hide_index=True,
            width="stretch",
        )
    by_tool = cost_report.get("by_tool") or {}
    if by_tool:
        st.markdown("**Tools**")
        st.dataframe(
            [{"Tool": key, "USD": value} for key, value in by_tool.items()],
            hide_index=True,
            width="stretch",
        )


def _render_tags(values: list[str] | list[Any], kind: str = "muted", raw_html: bool = False) -> str:
    if raw_html:
        return " ".join(str(value) for value in values)
    return "".join(_pill(str(value), kind) for value in values if str(value).strip())


def _pill(text: str, kind: str = "muted") -> str:
    text = html.escape(str(text))
    return f"<span class='tag tag-{kind}'>{text}</span>"


def _info_panel(title: str, body: str) -> str:
    return (
        "<div class='info-panel'>"
        f"<div class='info-title'>{html.escape(title)}</div>"
        f"<div class='info-body'>{html.escape(body)}</div>"
        "</div>"
    )


def _bullet_list(values: list[Any]) -> str:
    items = [str(value).strip() for value in values if str(value).strip()]
    if not items:
        return ""
    return "\n".join(f"- {html.escape(item)}" for item in items)


def _bullets_panel(title: str, values: list[Any]) -> str:
    items = [str(value).strip() for value in values if str(value).strip()]
    if not items:
        return _info_panel(title, "Keine Daten.")
    bullets = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    return (
        "<div class='info-panel'>"
        f"<div class='info-title'>{html.escape(title)}</div>"
        f"<ul style='margin:0.35rem 0 0 1.1rem;padding:0;color:var(--text);'>{bullets}</ul>"
        "</div>"
    )


def _apply_styles() -> None:
    st.markdown(
        """
        <style>
          :root {
            --bg: #07111f;
            --surface: #0e1b2c;
            --surface-2: #13263d;
            --surface-3: #18324d;
            --border: #24415f;
            --text: #edf4ff;
            --muted: #bfd0e2;
            --accent: #5da0ff;
            --accent-strong: #8bc4ff;
            --accent-soft: rgba(93, 160, 255, 0.14);
            --good: #57c58f;
            --warn: #f0b85f;
            --bad: #ef7b7b;
            --navy: #06101c;
          }

          html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            letter-spacing: 0;
          }

          .stApp {
            background: var(--bg);
            color: var(--text);
          }

          [data-testid="stAppViewContainer"],
          [data-testid="stAppViewContainer"] > .main,
          .main,
          .main .block-container {
            background: var(--bg);
          }

          .main .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
          }

          [data-testid="stVerticalBlock"] {
            background: transparent;
          }

          section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0a1728 0%, #07111f 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.05);
          }

          section[data-testid="stSidebar"] * {
            color: #d9e7fb;
          }

          section[data-testid="stSidebar"] input,
          section[data-testid="stSidebar"] textarea,
          section[data-testid="stSidebar"] .stSelectbox,
          section[data-testid="stSidebar"] .stMultiSelect,
          section[data-testid="stSidebar"] .stNumberInput {
            color: #10202a;
          }

          section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] *,
          section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] input,
          section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] span {
            color: #111827 !important;
          }

          section[data-testid="stSidebar"] .stButton button {
            background: #17314f;
            color: #f6fbfc;
            border: 1px solid rgba(93, 160, 255, 0.18);
          }

          section[data-testid="stSidebar"] .stButton button:hover {
            background: #21456f;
            border-color: rgba(93, 160, 255, 0.28);
          }

          .app-shell {
            margin-bottom: 1rem;
          }

          .app-header {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            align-items: flex-start;
            padding: 1rem 1.1rem;
            background: linear-gradient(135deg, #0d1c31 0%, #132947 55%, #173d67 100%);
            border: 1px solid rgba(93, 160, 255, 0.14);
            border-radius: 12px;
          }

          .app-header h1 {
            margin: 0;
            font-size: 1.6rem;
            line-height: 1.15;
            color: #f4fbfc;
          }

          .app-header p {
            margin: 0.35rem 0 0 0;
            color: #b9cbe0;
          }

          .eyebrow {
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.72rem;
            color: #8bc4ff;
            font-weight: 700;
            margin-bottom: 0.25rem;
          }

          .header-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            justify-content: flex-end;
            align-items: center;
          }

          .tag {
            display: inline-flex;
            align-items: center;
            gap: 0.25rem;
            padding: 0.25rem 0.6rem;
            border-radius: 999px;
            border: 1px solid transparent;
            font-size: 0.76rem;
            font-weight: 600;
            line-height: 1;
            white-space: nowrap;
          }

          .tag-muted {
            background: var(--surface-2);
            border-color: var(--border);
            color: #d6e3f5;
          }

          .tag-accent {
            background: var(--accent-soft);
            border-color: rgba(15, 118, 110, 0.2);
            color: var(--accent);
          }

          .tag-success {
            background: rgba(21, 111, 59, 0.10);
            border-color: rgba(21, 111, 59, 0.18);
            color: var(--good);
          }

          .tag-warn {
            background: rgba(154, 103, 0, 0.10);
            border-color: rgba(154, 103, 0, 0.18);
            color: var(--warn);
          }

          .tag-bad {
            background: rgba(163, 34, 34, 0.10);
            border-color: rgba(163, 34, 34, 0.18);
            color: var(--bad);
          }

          .info-panel {
            padding: 1rem 1rem;
            background: linear-gradient(180deg, #112237 0%, #0c1828 100%);
            border: 1px solid var(--border);
            border-radius: 12px;
          }

          .info-title {
            font-weight: 700;
            margin-bottom: 0.25rem;
          }

          .info-body {
            color: var(--muted);
          }

          div[data-testid="stMetric"] {
            background: linear-gradient(180deg, #11243a 0%, #0c1727 100%);
            border: 1px solid rgba(95, 142, 196, 0.42);
            border-radius: 12px;
            padding: 0.8rem 0.9rem;
            box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.05);
          }

          div[data-testid="stMetricLabel"] {
            color: #d8e6f7;
          }

          div[data-testid="stMetricValue"] {
            color: #f7fbff;
          }

          div[data-testid="stMetricDelta"] {
            color: #8bc4ff;
          }

          .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: transparent;
          }

          .stTabs [data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            border: 1px solid transparent;
            background: #152842;
            color: #d7e4f1;
            padding: 0.55rem 0.9rem;
            font-weight: 600;
          }

          .stTabs [aria-selected="true"] {
            background: #0f1f33;
            border-color: var(--border);
            color: var(--accent-strong);
          }

          .stTabs [data-baseweb="tab-panel"] {
            background: transparent;
          }

          .stForm {
            background: linear-gradient(180deg, #0f1e30 0%, #0a1624 100%);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1rem;
          }

          .stTextInput input,
          .stTextArea textarea,
          .stNumberInput input,
          .stSelectbox div[data-baseweb="select"] > div,
          .stMultiSelect div[data-baseweb="select"] > div {
            background: #dce6f2;
            border-color: #89a6c8;
            color: #111827;
          }

          .stMultiSelect div[data-baseweb="select"] *,
          .stMultiSelect div[data-baseweb="select"] input,
          .stMultiSelect div[data-baseweb="select"] span {
            color: #111827 !important;
          }

          .stSelectbox div[data-baseweb="select"] svg,
          .stSelectbox div[data-baseweb="select"] button,
          .stSelectbox div[data-baseweb="select"] button svg {
            color: #111827 !important;
            fill: #111827 !important;
            stroke: #111827 !important;
          }

          .stTextInput input:hover,
          .stTextArea textarea:hover,
          .stNumberInput input:hover,
          .stSelectbox div[data-baseweb="select"] > div:hover,
          .stMultiSelect div[data-baseweb="select"] > div:hover {
            border-color: #5d84b5;
          }

          .stTextInput input:focus,
          .stTextArea textarea:focus,
          .stNumberInput input:focus {
            background: #d5e0ed;
            border-color: #5d84b5;
            box-shadow: 0 0 0 1px rgba(93, 132, 181, 0.28);
          }

          .stTextInput input::placeholder,
          .stTextArea textarea::placeholder {
            color: #5a6780;
          }

          .stButton button {
            border-radius: 10px;
            font-weight: 600;
            background: #335f9e;
            color: #f7fbfc;
            border: 1px solid rgba(93, 160, 255, 0.2);
          }

          .stButton button:hover {
            background: #4572ae;
            border-color: rgba(93, 160, 255, 0.34);
          }

          .stDownloadButton button {
            border-radius: 10px;
            font-weight: 600;
            background: #223d63;
            color: #f7fbfc;
            border: 1px solid rgba(93, 160, 255, 0.16);
          }

          .stDownloadButton button:hover {
            background: #2f527f;
          }

          div[data-testid="stButtonGroup"] button[aria-checked="true"],
          div[data-testid="stButtonGroup"] button[aria-selected="true"],
          div[data-testid="stButtonGroup"] button[aria-current="true"],
          div[data-testid="stButtonGroup"] button[aria-pressed="true"],
          div[data-baseweb="button-group"] button[aria-checked="true"],
          div[data-baseweb="button-group"] button[aria-selected="true"],
          div[data-baseweb="button-group"] button[aria-current="true"],
          div[data-baseweb="button-group"] button[aria-pressed="true"] {
            background: linear-gradient(180deg, #2f6fbe 0%, #24579a 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(145, 192, 255, 0.75) !important;
            box-shadow: inset 0 -1px 0 0 rgba(255, 255, 255, 0.12) !important;
          }

          div[data-testid="stButtonGroup"] button[aria-checked="false"],
          div[data-testid="stButtonGroup"] button[aria-selected="false"],
          div[data-testid="stButtonGroup"] button[aria-current="false"],
          div[data-testid="stButtonGroup"] button[aria-pressed="false"],
          div[data-baseweb="button-group"] button[aria-checked="false"],
          div[data-baseweb="button-group"] button[aria-selected="false"],
          div[data-baseweb="button-group"] button[aria-current="false"],
          div[data-baseweb="button-group"] button[aria-pressed="false"] {
            background: #2a3440 !important;
            color: #d5dce5 !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            box-shadow: none !important;
          }

          section[data-testid="stSidebar"] [data-testid="stExpander"] {
            background: #12253b;
            border: 1px solid rgba(145, 192, 255, 0.18);
            border-radius: 10px;
            overflow: hidden;
          }

          section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
          section[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
          section[data-testid="stSidebar"] [data-testid="stExpander"] summary span {
            color: #f0f6ff !important;
          }

          section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
            background: #17314f;
          }

        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    st.session_state.setdefault("user_id", DEFAULT_USER_ID)
    st.session_state.setdefault("profile_create_open", False)
    st.session_state.setdefault("profile_create_name", "")
    st.session_state.setdefault("gmail_sources", [])
    st.session_state.setdefault("gmail_messages", [])
    st.session_state.setdefault("gmail_max_messages", 20)
    st.session_state.setdefault("gmail_lookback_days", 365)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("last_inputs", {})
    st.session_state.setdefault("last_error", "")
    st.session_state.setdefault("preference_sources", [])
    st.session_state.setdefault("parsed_request", {})
    st.session_state.setdefault("main_view", "KI")


def _sync_runtime_env() -> None:
    os.environ["AI_PROVIDER"] = "openai"
    os.environ.setdefault("TRAVEL_FAST_PLANNING", "true")


def _uploaded_sources_from_files(files: list[Any]) -> list[PreferenceSource]:
    sources: list[PreferenceSource] = []
    for uploaded in files or []:
        try:
            raw = uploaded.getvalue()
            text = raw.decode("utf-8-sig", errors="replace")
        except Exception:
            text = ""
        if not text.strip():
            continue
        sources.append(
            PreferenceSource(
                source_type="uploaded_file",
                name=getattr(uploaded, "name", "upload"),
                text=text[:12000],
            )
        )
    return sources


def _source_to_dict(source: PreferenceSource) -> dict[str, Any]:
    return {
        "source_type": source.source_type,
        "name": source.name,
        "text": source.text,
    }


def _profile_to_dict(profile: Any) -> dict[str, Any]:
    if hasattr(profile, "to_dict"):
        return profile.to_dict()
    if is_dataclass(profile):
        return asdict(profile)
    return dict(profile)


def _result_to_dict(result: TravelPlanResult) -> dict[str, Any]:
    return asdict(result)


def _request_to_dict(request: TravelRequest) -> dict[str, Any]:
    return asdict(request)


def _compose_briefing(request_text: str, revision_text: str) -> str:
    parts = [request_text.strip()]
    if revision_text.strip():
        parts.append(f"Anpassung: {revision_text.strip()}")
    return "\n\n".join(part for part in parts if part)


def _parse_csv_input(value: str) -> list[str]:
    if not value.strip():
        return []
    items = [item.strip() for item in value.split(",")]
    return [item for item in items if item]


def _merge_unique(*groups: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for value in group:
            normalized = str(value).strip().lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            result.append(normalized)
    return result


def _choice_label(value: str, choices: list[tuple[str, str]]) -> str:
    normalized = str(value).strip().lower()
    for label, internal in choices:
        if str(internal).strip().lower() == normalized:
            return label
    return choices[0][0] if choices else str(value)


def _choice_value(label: str, choices: list[tuple[str, str]]) -> str:
    normalized = str(label).strip().lower()
    for choice_label, internal in choices:
        if str(choice_label).strip().lower() == normalized:
            return internal
    return choices[0][1] if choices else str(label)


def _choice_labels(values: list[str], choices: list[tuple[str, str]]) -> list[str]:
    wanted = {str(value).strip().lower() for value in values if str(value).strip()}
    return [label for label, internal in choices if str(internal).strip().lower() in wanted]


def _choice_values(labels: list[str], choices: list[tuple[str, str]]) -> list[str]:
    wanted = {str(label).strip().lower() for label in labels if str(label).strip()}
    return [internal for label, internal in choices if str(label).strip().lower() in wanted]


def _multiselect_default(options: list[str], values: list[str]) -> list[str]:
    wanted = {str(value).strip().lower() for value in values if str(value).strip()}
    return [option for option in options if option.lower() in wanted]


def _display_interests(values: list[str]) -> list[str]:
    wanted = {str(value).strip().lower() for value in values if str(value).strip()}
    return [label for label, internal in INTEREST_CHOICES if str(internal).strip().lower() in wanted]


def _index_for(options: list[str], value: str) -> int:
    normalized = str(value).strip().lower()
    for index, option in enumerate(options):
        if option.lower() == normalized:
            return index
    return 0


def _safe_user_id(value: str) -> str:
    cleaned = "".join(char for char in str(value) if char.isalnum() or char in ("-", "_")).strip()
    return cleaned or DEFAULT_USER_ID


def _format_currency(value: float, currency: str = "EUR") -> str:
    symbol = {"EUR": "€", "USD": "$"}.get(str(currency).upper(), str(currency))
    return f"{value:,.0f} {symbol}".replace(",", ".")


def _format_hours(value: float) -> str:
    if value.is_integer():
        return f"{int(value)} h"
    return f"{value:.1f} h"


def _truncate(text: str, limit: int = 180) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "..."


def _render_tags(values: list[Any], kind: str = "muted", raw_html: bool = False) -> str:
    if raw_html:
        return "".join(str(value) for value in values)
    return "".join(_pill(str(value), kind) for value in values if str(value).strip())


def _pill(text: str, kind: str = "muted") -> str:
    text = html.escape(str(text))
    return f"<span class='tag tag-{kind}'>{text}</span>"


def _info_panel(title: str, body: str) -> str:
    return (
        "<div class='info-panel'>"
        f"<div class='info-title'>{html.escape(title)}</div>"
        f"<div class='info-body'>{html.escape(body)}</div>"
        "</div>"
    )


def _bullet_list(values: list[Any]) -> str:
    items = [str(value).strip() for value in values if str(value).strip()]
    return "\n".join(f"- {html.escape(item)}" for item in items)


def _disconnect_gmail(user_id: str) -> bool:
    if callable(disconnect_gmail_user):
        return bool(disconnect_gmail_user(user_id))
    token_dir = Path(os.getenv("GMAIL_TOKEN_DIR", "data/gmail_tokens"))
    token_path = token_dir / f"{_safe_user_id(user_id)}.json"
    if not token_path.exists():
        return False
    token_path.unlink()
    return True


if __name__ == "__main__":
    main()


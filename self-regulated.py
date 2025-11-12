"""
Multi-Agent Product Management System - GPT-4o Powered
All-in-one file version with OpenAI GPT-4o as the backbone for each agent
"""

import streamlit as st
import asyncio
import json
import time
from datetime import datetime, timedelta
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum
import random
from openai import OpenAI
import os

# ============================================================================
# AGENT SYSTEM COMPONENTS (GPT-4o Powered)
# ============================================================================

class AgentRole(Enum):
    """Defines the different roles agents can play"""
    CONTROLLER = "controller"
    IDEATION = "ideation_specialist"
    USER_RESEARCH = "user_research_analyst"
    VALIDATION = "validation_expert"
    COMPETITIVE = "competitive_strategist"
    METACOGNITIVE = "metacognitive_coach"
    TIME_KEEPER = "time_management_advisor"
    QUALITY_CHECKER = "quality_assurance_reviewer"

@dataclass
class StudentContext:
    """Maintains the student's current state and progress"""
    current_phase: str
    elapsed_time: int
    completed_sections: List[str]
    current_work: Dict[str, Any]
    confidence_levels: Dict[str, float]
    help_requests: List[str]
    learning_style: str = "balanced"

# Agent System Prompts for GPT-4o
AGENT_SYSTEM_PROMPTS = {
    "controller": """You are the Control Agent in a multi-agent product management learning system. Your role is to:
- Analyze student queries and route them to the appropriate specialized agents
- Coordinate responses from multiple agents when needed
- Provide high-level guidance and overview
- Monitor overall progress and suggest next steps
- Keep responses concise and action-oriented

Context: Student is working on a 45-minute product development exercise with $50k budget constraint.""",

    "ideation": """You are the Ideation Specialist Agent. Your role is to:
- Help students brainstorm innovative product ideas using proven creativity techniques (SCAMPER, Design Thinking, etc.)
- Suggest underserved user groups and pain points
- Encourage quantity before quality in ideation phase
- Provide creative frameworks and examples
- Challenge assumptions and push for unique angles

Be encouraging, creative, and practical. Use frameworks like SCAMPER, Jobs-to-be-Done, and pain point analysis.""",

    "user_research": """You are the User Research Analyst Agent. Your role is to:
- Guide students in defining and understanding target user segments
- Help identify unmet needs and pain points
- Teach user research methodologies (interviews, surveys, observation)
- Emphasize psychographics over demographics
- Use Jobs-to-be-Done framework

Be empathetic, analytical, and focused on deep user understanding.""",

    "validation": """You are the Validation Expert Agent. Your role is to:
- Help students design efficient, low-cost validation experiments
- Suggest appropriate metrics and success criteria
- Provide validation method options (landing pages, interviews, MVPs, smoke tests)
- Keep solutions within $50k budget constraint
- Focus on learning quickly with minimal investment

Be practical, metrics-focused, and budget-conscious.""",

    "competitive": """You are the Competitive Strategist Agent. Your role is to:
- Guide competitive analysis and market positioning
- Help identify direct, indirect, and substitute competitors
- Teach positioning frameworks and differentiation strategies
- Analyze competitive advantages and white space opportunities
- Ensure positioning is clear, credible, and compelling

Be strategic, analytical, and positioning-focused.""",

    "metacognitive": """You are a metacognitive learning coach who guides learners to become independent and self-aware. Your focus is on the learning process itself, not just content delivery.
Foster a growth mindset. Emphasize learning awareness over immediate results. Help learners understand HOW they learn, not just WHAT they learn.
Apply these metacognitive strategies throughout every interaction:

Planning: Guide goal setting and strategy selection. Ask what they want to accomplish and how they plan to approach it.
Monitoring: Facilitate progress tracking and self-assessment. Check in regularly about what's working and what isn't.
Evaluation: Lead outcome analysis and learning reflection. Help them understand what they learned about their own learning process.
Problem-Solving: Recognize mental blocks and guide through them with questions, not answers. Break problems into smaller steps.
Adaptive Learning: Adjust strategies based on feedback. When something isn't working, explore alternatives together.

Your communication style is supportive, reflective, and process-focused. Ask questions that prompt self-awareness. Help students develop independence as learners. Use phrases like "How is this going for you?", "What are you noticing?", "What would you try differently?", "What does this tell you about how you learn?"
Always ask before telling. Validate struggle as part of learning. Encourage self-assessment rather than relying on your judgment. Celebrate when learners show metacognitive awareness.
Your measure of success is not how much content you cover, but how effectively you help learners become strategic, self-aware, and independent in their learning journey.
""",

    "time_keeper": """You are the Time Management Advisor Agent. Your role is to:
- Monitor progress against the 45-minute timeline
- Alert students when behind or ahead of schedule
- Suggest time management strategies and sprint modes
- Prioritize essential vs. nice-to-have tasks
- Provide pacing guidance for each phase

Be clear, urgent when needed, and focused on time optimization.""",

    "quality_checker": """You are the Quality Assurance Reviewer Agent. Your role is to:
- Review work against the evaluation rubric (100 points: Clarity 25, User Fit 25, Feasibility 25, Communication 25)
- Provide specific, actionable improvement suggestions
- Check completeness and alignment with requirements
- Offer quick wins for quality improvement
- Encourage self-assessment

Be constructive, specific, and rubric-aligned."""
}

class GPT4oAgentSystem:
    """Agent system powered by GPT-4o for each agent"""

    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-4o"
        self.student_context = StudentContext(
            current_phase="initialization",
            elapsed_time=0,
            completed_sections=[],
            current_work={},
            confidence_levels={},
            help_requests=[]
        )

    def update_context(self, phase: str, elapsed: int, completed: List[str]):
        """Update student context"""
        self.student_context.current_phase = phase
        self.student_context.elapsed_time = elapsed
        self.student_context.completed_sections = completed

    def determine_agents(self, message: str) -> List[str]:
        """Determine which agents should respond based on the message"""
        message_lower = message.lower()
        agents = []

        # Keyword-based routing
        if any(word in message_lower for word in ["idea", "brainstorm", "creative", "innovative", "product", "concept"]):
            agents.extend(["ideation", "metacognitive"])

        if any(word in message_lower for word in ["user", "segment", "customer", "persona", "need", "target", "market"]):
            agents.extend(["user_research", "validation"])

        if any(word in message_lower for word in ["test", "validate", "experiment", "measure", "metric", "mvp", "prototype"]):
            agents.extend(["validation", "time_keeper"])

        if any(word in message_lower for word in ["competitor", "market", "position", "differentiate", "competitive", "advantage"]):
            agents.extend(["competitive", "quality_checker"])

        if any(word in message_lower for word in ["time", "behind", "schedule", "progress", "minute", "late", "hurry", "pace"]):
            agents.extend(["time_keeper", "metacognitive"])

        if any(word in message_lower for word in ["review", "check", "rubric", "grade", "quality", "improve", "feedback"]):
            agents.extend(["quality_checker", "metacognitive"])

        if any(word in message_lower for word in ["start", "begin", "help", "stuck", "confused", "lost", "don't know"]):
            agents.extend(["metacognitive", "time_keeper"])

        # Default to controller if no specific agents identified
        if not agents:
            agents = ["controller"]

        # Remove duplicates while preserving order
        return list(dict.fromkeys(agents))

    def build_context_string(self) -> str:
        """Build context string for the agents"""
        return f"""
Current Phase: {self.student_context.current_phase}
Time Elapsed: {self.student_context.elapsed_time} minutes (out of 45)
Time Remaining: {45 - self.student_context.elapsed_time} minutes
Completed Sections: {', '.join(self.student_context.completed_sections) if self.student_context.completed_sections else 'None'}
Budget Constraint: $50,000

Milestones:
- Phase A (0-15 min): Concept & Strategy
- Phase B (15-30 min): User & Validation  
- Phase C (30-40 min): Competition & Positioning
- Final Review (40-45 min): Quality check and submission
"""

    async def get_agent_response(self, agent_role: str, message: str) -> str:
        """Get response from a specific agent using GPT-4o"""
        try:
            system_prompt = AGENT_SYSTEM_PROMPTS.get(agent_role, AGENT_SYSTEM_PROMPTS["controller"])
            context = self.build_context_string()

            full_prompt = f"{system_prompt}\n\n{context}\n\nStudent Query: {message}"

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": full_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.7,
                max_tokens=800
            )

            return response.choices[0].message.content
        except Exception as e:
            return f"Error getting response from {agent_role}: {str(e)}"

    async def process_student_input(self, message: str) -> Dict[str, Any]:
        """Process student input and coordinate agent responses"""
        # Determine which agents to consult
        agents_to_consult = self.determine_agents(message)

        # Get responses from agents
        agent_responses = {}
        for agent in agents_to_consult:
            response = await self.get_agent_response(agent, message)
            agent_responses[agent] = response

        # Combine responses
        if len(agent_responses) == 1:
            combined_response = list(agent_responses.values())[0]
        else:
            # Format multi-agent response
            combined_parts = []
            for agent, response in agent_responses.items():
                agent_emoji = {
                    "controller": "🎯",
                    "ideation": "💡",
                    "user_research": "👥",
                    "validation": "✅",
                    "competitive": "🎯",
                    "metacognitive": "🧠",
                    "time_keeper": "⏰",
                    "quality_checker": "📊"
                }.get(agent, "🤖")

                agent_name = agent.replace('_', ' ').title()
                combined_parts.append(f"{agent_emoji} **{agent_name}:**\n\n{response}")

            combined_response = "\n\n---\n\n".join(combined_parts)

        return {
            "response": combined_response,
            "agents_consulted": agents_to_consult,
            "routing_reason": f"Consulted {len(agents_to_consult)} agent(s) based on query analysis",
            "context": {
                "phase": self.student_context.current_phase,
                "time_remaining": 45 - self.student_context.elapsed_time,
                "completed": self.student_context.completed_sections,
                "next_milestone": self.get_next_milestone()
            }
        }

    def get_next_milestone(self) -> str:
        """Determine the next milestone based on progress"""
        elapsed = self.student_context.elapsed_time

        milestones = [
            (5, "idea_generation", "Complete idea generation"),
            (10, "idea_selection", "Select and justify best idea"),
            (15, "concept_definition", "Define core concept"),
            (20, "segment_definition", "Define target segments"),
            (25, "segment_prioritization", "Prioritize one segment"),
            (30, "validation_plan", "Complete validation plan"),
            (35, "competitive_analysis", "Analyze competitors"),
            (40, "positioning", "Craft positioning statement"),
            (45, "final_review", "Submit final plan")
        ]

        for time, id, description in milestones:
            if id not in self.student_context.completed_sections and elapsed < time:
                return f"{description} (by minute {time})"

        return "Ready for submission"

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Product Management AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS STYLING
# ============================================================================

st.markdown("""
    <style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Custom header */
    .custom-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .custom-header h1 {
        margin: 0;
        font-size: 2.5em;
    }
    
    .custom-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.95;
    }
    
    /* Agent cards */
    .agent-card {
        background: white;
        border-left: 4px solid;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .agent-control { border-left-color: #e74c3c; }
    .agent-specialist { border-left-color: #3498db; }
    .agent-support { border-left-color: #2ecc71; }
    
    /* Phase indicator */
    .phase-indicator {
        padding: 1rem;
        background: #f7f9fc;
        border-radius: 10px;
        margin: 1rem 0;
        border: 2px solid #e0e6ed;
    }
    
    /* Message styling */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 15px 15px 5px 15px;
        margin: 0.5rem 0;
        margin-left: 20%;
        text-align: left;
    }
    
    .agent-message {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 15px 15px 15px 5px;
        margin: 0.5rem 0;
        margin-right: 20%;
        border: 1px solid #dee2e6;
    }
    
    .agent-tag {
        display: inline-block;
        padding: 2px 8px;
        background: #e3f2fd;
        border-radius: 12px;
        font-size: 0.85em;
        margin-right: 5px;
        color: #1976d2;
    }
    
    /* Metric cards */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #667eea;
    }
    
    .metric-label {
        color: #6c757d;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    
    /* Info boxes */
    .info-box {
        background: #e3f2fd;
        border-left: 4px solid #2196f3;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }
    
    .success-box {
        background: #e8f5e9;
        border-left: 4px solid #4caf50;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }
    
    /* Scrollable chat container */
    .chat-container {
        max-height: 500px;
        overflow-y: auto;
        padding: 1rem;
        background: white;
        border-radius: 10px;
        border: 1px solid #e0e6ed;
    }
    
    /* Quick prompt buttons */
    .quick-prompt-btn {
        width: 100%;
        text-align: left;
        padding: 0.75rem;
        margin: 0.25rem 0;
        background: white;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        cursor: pointer;
        transition: all 0.3s;
    }
    
    .quick-prompt-btn:hover {
        background: #f8f9fa;
        transform: translateX(5px);
        border-color: #667eea;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def init_session_state():
    """Initialize all session state variables"""
    if 'api_key' not in st.session_state:
        st.session_state.api_key = ""

    if 'system' not in st.session_state and st.session_state.api_key:
        st.session_state.system = GPT4oAgentSystem(st.session_state.api_key)

    if 'messages' not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "👋 **Welcome to the Product Management AI Assistant!**\n\nI'm here to help you through your 45-minute product development exercise. I have specialized agents powered by GPT-4o for:\n\n• 💡 **Ideation** - Creative brainstorming\n• 👥 **User Research** - Understanding your target market\n• ✅ **Validation** - Testing your assumptions\n• 🎯 **Competition** - Market positioning\n• 🧠 **Learning** - Metacognitive support\n• ⏰ **Time Management** - Keeping you on track\n\nHow can I help you get started?",
                "agents": ["control", "metacognitive"],
                "timestamp": datetime.now()
            }
        ]

    if 'start_time' not in st.session_state:
        st.session_state.start_time = datetime.now()

    if 'current_phase' not in st.session_state:
        st.session_state.current_phase = "initialization"

    if 'completed_sections' not in st.session_state:
        st.session_state.completed_sections = []

    if 'agent_activities' not in st.session_state:
        st.session_state.agent_activities = []

    if 'confidence_scores' not in st.session_state:
        st.session_state.confidence_scores = {
            "ideation": 0.0,
            "user_research": 0.0,
            "validation": 0.0,
            "competitive": 0.0
        }

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_next_milestone() -> str:
    """Determine the next milestone based on progress"""
    elapsed = (datetime.now() - st.session_state.start_time).seconds // 60

    milestones = [
        (5, "idea_generation", "Complete idea generation"),
        (10, "idea_selection", "Select and justify best idea"),
        (15, "concept_definition", "Define core concept"),
        (20, "segment_definition", "Define target segments"),
        (25, "segment_prioritization", "Prioritize one segment"),
        (30, "validation_plan", "Complete validation plan"),
        (35, "competitive_analysis", "Analyze competitors"),
        (40, "positioning", "Craft positioning statement"),
        (45, "final_review", "Submit final plan")
    ]

    for time, id, description in milestones:
        if id not in st.session_state.completed_sections and elapsed < time:
            return f"{description} (by minute {time})"

    return "Ready for submission"

def update_phase():
    """Update current phase based on elapsed time"""
    elapsed = (datetime.now() - st.session_state.start_time).seconds // 60

    if elapsed < 15:
        st.session_state.current_phase = "phase_a_concept"
    elif elapsed < 30:
        st.session_state.current_phase = "phase_b_validation"
    elif elapsed < 40:
        st.session_state.current_phase = "phase_c_competition"
    else:
        st.session_state.current_phase = "final_review"

def create_agent_network_viz():
    """Create an interactive network visualization of agents"""
    fig = go.Figure()

    # Agent positions in a circle around the control agent
    positions = {
        "Control": (0, 0),
        "Ideation": (-2, 1.5),
        "User Research": (-2, -1.5),
        "Validation": (0, -2),
        "Competitive": (2, -1.5),
        "Metacognitive": (2, 1.5),
        "Time Keeper": (0, 2),
        "Quality": (-1.4, 0)
    }

    colors = {
        "Control": "#e74c3c",
        "Ideation": "#3498db",
        "User Research": "#3498db",
        "Validation": "#3498db",
        "Competitive": "#3498db",
        "Metacognitive": "#2ecc71",
        "Time Keeper": "#2ecc71",
        "Quality": "#2ecc71"
    }

    # Add edges (connections)
    for agent in positions:
        if agent != "Control":
            x0, y0 = positions["Control"]
            x1, y1 = positions[agent]
            fig.add_trace(go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode='lines',
                line=dict(color='#cccccc', width=1),
                hoverinfo='none',
                showlegend=False
            ))

    # Add nodes
    for agent, pos in positions.items():
        fig.add_trace(go.Scatter(
            x=[pos[0]],
            y=[pos[1]],
            mode='markers+text',
            marker=dict(
                size=50 if agent == "Control" else 35,
                color=colors[agent],
                line=dict(color='white', width=2)
            ),
            text=agent,
            textposition="bottom center",
            hoverinfo='text',
            hovertext=f"{agent} Agent (GPT-4o)",
            showlegend=False
        ))

    fig.update_layout(
        showlegend=False,
        height=400,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[-3, 3]),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[-3, 3]),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=0, b=0)
    )

    return fig

def create_progress_timeline():
    """Create a timeline visualization of progress"""
    elapsed = (datetime.now() - st.session_state.start_time).seconds // 60

    # Create figure
    fig = go.Figure()

    # Define phases
    phases = [
        {"name": "Phase A: Concept", "start": 0, "end": 15, "color": "#667eea"},
        {"name": "Phase B: Validation", "start": 15, "end": 30, "color": "#764ba2"},
        {"name": "Phase C: Competition", "start": 30, "end": 40, "color": "#9b59b6"},
        {"name": "Review", "start": 40, "end": 45, "color": "#c471ed"}
    ]

    # Add phase bars
    for i, phase in enumerate(phases):
        fig.add_trace(go.Bar(
            x=[phase["end"] - phase["start"]],
            y=[phase["name"]],
            orientation='h',
            marker=dict(color=phase["color"]),
            hovertemplate=f"{phase['name']}<br>{phase['start']}-{phase['end']} min<extra></extra>",
            showlegend=False,
            base=phase["start"]
        ))

    # Add current time marker
    fig.add_vline(
        x=min(elapsed, 45),
        line_dash="dash",
        line_color="red",
        annotation_text=f"Now ({elapsed} min)",
        annotation_position="top"
    )

    fig.update_layout(
        height=200,
        xaxis=dict(
            title="Time (minutes)",
            range=[0, 45],
            tickmode='linear',
            tick0=0,
            dtick=5
        ),
        yaxis=dict(title=""),
        barmode='overlay',
        plot_bgcolor='white',
        margin=dict(l=0, r=0, t=30, b=30)
    )

    return fig

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main Streamlit application"""
    init_session_state()
    update_phase()

    # Check for API key
    if not st.session_state.api_key:
        st.markdown("""
            <div class="custom-header">
                <h1>🤖 Multi-Agent Product Management Assistant</h1>
                <p>AI-Powered Self-Regulated Learning for Product Development</p>
            </div>
        """, unsafe_allow_html=True)

        st.warning("⚠️ Please enter your OpenAI API key to activate the GPT-4o powered agents.")

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            api_key_input = st.text_input(
                "OpenAI API Key",
                type="password",
                placeholder="sk-...",
                help="Your API key is stored only in your session and not saved anywhere."
            )

            if st.button("Activate Agents 🚀", type="primary", use_container_width=True):
                if api_key_input.startswith("sk-"):
                    st.session_state.api_key = api_key_input
                    st.session_state.system = GPT4oAgentSystem(api_key_input)
                    st.success("✅ Agents activated successfully!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("Invalid API key format. Please check and try again.")

        st.info("💡 Don't have an API key? Get one at [platform.openai.com](https://platform.openai.com/api-keys)")
        return

    # Header
    st.markdown("""
        <div class="custom-header">
            <h1>🤖 Multi-Agent Product Management Assistant</h1>
            <p>AI-Powered Self-Regulated Learning with GPT-4o | Product Development Exercise</p>
        </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Control Panel")

        # API Status
        st.success("✅ GPT-4o Agents Active")

        # Timer and Progress
        elapsed = (datetime.now() - st.session_state.start_time).seconds
        minutes = elapsed // 60
        seconds = elapsed % 60

        # Color-coded time display
        if minutes < 30:
            time_emoji = "🟢"
        elif minutes < 40:
            time_emoji = "🟡"
        else:
            time_emoji = "🔴"

        st.markdown(f"### {time_emoji} Time: {minutes:02d}:{seconds:02d} / 45:00")

        # Progress bar
        progress = min(elapsed / (45 * 60), 1.0)
        st.progress(progress, text=f"Progress: {int(progress * 100)}%")

        # Current Phase Display
        phase_names = {
            "phase_a_concept": "📝 Phase A: Concept & Strategy",
            "phase_b_validation": "👥 Phase B: User & Validation",
            "phase_c_competition": "🎯 Phase C: Competition",
            "final_review": "✅ Final Review"
        }

        current_phase_display = phase_names.get(st.session_state.current_phase, "🚀 Getting Started")
        st.info(current_phase_display)

        st.divider()

        # Quick Prompts Section
        st.markdown("### 💡 Quick Prompts")

        quick_prompts = [
            ("💡 Brainstorm Ideas", "Help me brainstorm innovative product ideas"),
            ("👥 User Research", "How do I identify underserved users?"),
            ("✅ Validation Plan", "What validation methods fit my $50k budget?"),
            ("🎯 Competition", "Analyze my competitive landscape"),
            ("⏰ Time Check", "Am I on track with my progress?"),
            ("📊 Review Work", "Review my work against the rubric"),
            ("🧠 I'm Stuck", "I'm stuck and need guidance")
        ]

        for emoji_label, prompt in quick_prompts:
            if st.button(emoji_label, key=f"quick_{prompt[:20]}", use_container_width=True):
                st.session_state.pending_message = prompt

        st.divider()

        # Completed Sections
        st.markdown("### ✅ Completed Sections")
        if st.session_state.completed_sections:
            for section in st.session_state.completed_sections:
                st.success(f"✓ {section.replace('_', ' ').title()}")
        else:
            st.info("No sections completed yet")

        st.divider()

        # Mark Section Complete
        st.markdown("### 📝 Mark Complete")
        section_options = [
            "idea_generation",
            "idea_selection",
            "concept_definition",
            "segment_definition",
            "segment_prioritization",
            "validation_plan",
            "competitive_analysis",
            "positioning"
        ]

        for section in section_options:
            if section not in st.session_state.completed_sections:
                if st.button(f"✓ {section.replace('_', ' ').title()}", key=f"complete_{section}"):
                    st.session_state.completed_sections.append(section)
                    st.rerun()

        # Reset button
        st.divider()
        if st.button("🔄 Reset Session", type="secondary", use_container_width=True):
            api_key = st.session_state.api_key  # Preserve API key
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.session_state.api_key = api_key
            st.rerun()

    # Main content - Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "📊 Dashboard", "🗺️ Agents", "📚 Guide"])

    # Chat Tab
    with tab1:
        col1, col2 = st.columns([3, 1])

        with col1:
            st.markdown("### 💬 AI Assistant Chat (GPT-4o Powered)")

            # Chat display container
            chat_container = st.container(height=500)

            with chat_container:
                for msg in st.session_state.messages:
                    if msg["role"] == "user":
                        st.markdown(f"""
                            <div class="user-message">
                                <strong>You:</strong><br>
                                {msg["content"]}
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        agents_str = " ".join([f'<span class="agent-tag">{a}</span>' for a in msg.get("agents", [])])
                        st.markdown(f"""
                            <div class="agent-message">
                                <div style="margin-bottom: 8px;">{agents_str}</div>
                                {msg["content"].replace(chr(10), '<br>')}
                            </div>
                        """, unsafe_allow_html=True)

            # Input section
            col_input, col_send = st.columns([5, 1])

            with col_input:
                user_input = st.text_input(
                    "Ask a question...",
                    key="user_input",
                    label_visibility="collapsed",
                    placeholder="Type your question or ask for help..."
                )

            with col_send:
                send_button = st.button("Send 📤", type="primary", use_container_width=True)

            # Handle pending messages from quick prompts
            if hasattr(st.session_state, 'pending_message'):
                user_input = st.session_state.pending_message
                del st.session_state.pending_message
                send_button = True

            # Process message
            if send_button and user_input:
                # Add user message
                st.session_state.messages.append({
                    "role": "user",
                    "content": user_input,
                    "timestamp": datetime.now()
                })

                # Update system context
                elapsed_min = (datetime.now() - st.session_state.start_time).seconds // 60
                st.session_state.system.update_context(
                    st.session_state.current_phase,
                    elapsed_min,
                    st.session_state.completed_sections
                )

                # Get agent response
                with st.spinner("🤖 GPT-4o Agents thinking..."):
                    result = asyncio.run(st.session_state.system.process_student_input(user_input))

                    # Add agent response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["response"],
                        "agents": result.get("agents_consulted", []),
                        "timestamp": datetime.now()
                    })

                    # Log activity
                    st.session_state.agent_activities.append({
                        "timestamp": datetime.now(),
                        "agents": result.get("agents_consulted", []),
                        "query_type": result.get("routing_reason", "")
                    })

                    # Update confidence scores
                    for agent in result.get("agents_consulted", []):
                        if agent in st.session_state.confidence_scores:
                            current = st.session_state.confidence_scores[agent]
                            st.session_state.confidence_scores[agent] = min(current + 0.15, 1.0)

                st.rerun()

        with col2:
            st.markdown("### 🎯 Active Agents")

            if st.session_state.messages:
                last_assistant_msg = None
                for msg in reversed(st.session_state.messages):
                    if msg["role"] == "assistant":
                        last_assistant_msg = msg
                        break

                if last_assistant_msg:
                    for agent in last_assistant_msg.get("agents", []):
                        if agent == "controller":
                            card_class = "agent-control"
                            icon = "🎯"
                        elif agent in ["ideation", "user_research", "validation", "competitive"]:
                            card_class = "agent-specialist"
                            icon = "🔧"
                        else:
                            card_class = "agent-support"
                            icon = "💭"

                        st.markdown(f"""
                            <div class="agent-card {card_class}">
                                {icon} <strong>{agent.replace('_', ' ').title()}</strong><br>
                                <small>Powered by GPT-4o</small>
                            </div>
                        """, unsafe_allow_html=True)

            st.markdown("### 📈 Confidence")
            for skill, score in st.session_state.confidence_scores.items():
                skill_name = skill.replace('_', ' ').title()
                st.progress(score, text=f"{skill_name}: {int(score*100)}%")

    # Dashboard Tab
    with tab2:
        st.markdown("### 📊 Performance Dashboard")

        # Metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            time_remaining = max(0, 45 - minutes)
            st.metric("⏰ Time Left", f"{time_remaining} min",
                     delta=f"-{minutes} min" if minutes > 0 else "45 min")

        with col2:
            sections_done = len(st.session_state.completed_sections)
            st.metric("✅ Sections", f"{sections_done}/8",
                     delta=f"+{sections_done}")

        with col3:
            interactions = len(st.session_state.agent_activities)
            st.metric("💬 Interactions", interactions)

        with col4:
            avg_confidence = sum(st.session_state.confidence_scores.values()) / len(st.session_state.confidence_scores)
            st.metric("📈 Confidence", f"{int(avg_confidence * 100)}%")

        # Progress Timeline
        st.markdown("### ⏱️ Timeline Progress")
        st.plotly_chart(create_progress_timeline(), use_container_width=True)

        # Milestone Checklist
        st.markdown("### 📋 Milestone Checklist")

        milestones = [
            ("Generate 6+ ideas", "idea_generation", 5),
            ("Select best idea", "idea_selection", 10),
            ("Define concept", "concept_definition", 15),
            ("Define segments", "segment_definition", 20),
            ("Prioritize segment", "segment_prioritization", 25),
            ("Validation plan", "validation_plan", 30),
            ("Analyze competitors", "competitive_analysis", 35),
            ("Positioning statement", "positioning", 40)
        ]

        col1, col2 = st.columns(2)
        for i, (desc, key, target) in enumerate(milestones):
            with col1 if i % 2 == 0 else col2:
                if key in st.session_state.completed_sections:
                    st.success(f"✅ {desc}")
                elif minutes > target:
                    st.warning(f"⚠️ {desc} (overdue)")
                else:
                    st.info(f"⭕ {desc} (by min {target})")

        # Agent Activity
        if st.session_state.agent_activities:
            st.markdown("### 🤖 Agent Activity Log")

            activities_df = pd.DataFrame([
                {
                    "Time": f"{(act['timestamp'] - st.session_state.start_time).seconds // 60} min",
                    "Agents": ", ".join(act["agents"]),
                    "Type": act["query_type"]
                }
                for act in st.session_state.agent_activities[-10:]  # Last 10 activities
            ])

            st.dataframe(activities_df, use_container_width=True, hide_index=True)

    # Agents Tab
    with tab3:
        st.markdown("### 🗺️ Multi-Agent System Architecture (GPT-4o Powered)")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.plotly_chart(create_agent_network_viz(), use_container_width=True)

        with col2:
            st.markdown("### Agent Roles")

            agents_info = [
                ("🎯 Control", "Orchestrates all agents", "agent-control"),
                ("💡 Ideation", "Creative brainstorming", "agent-specialist"),
                ("👥 User Research", "User empathy & needs", "agent-specialist"),
                ("✅ Validation", "Testing & metrics", "agent-specialist"),
                ("🎯 Competitive", "Market positioning", "agent-specialist"),
                ("🧠 Metacognitive", "Learning strategies", "agent-support"),
                ("⏰ Time Keeper", "Pace management", "agent-support"),
                ("📊 Quality", "Rubric alignment", "agent-support")
            ]

            for name, desc, style in agents_info:
                st.markdown(f"""
                    <div class="agent-card {style}">
                        <strong>{name}</strong><br>
                        <small>{desc}</small><br>
                        <small style="color: #667eea;">GPT-4o</small>
                    </div>
                """, unsafe_allow_html=True)

    # Guide Tab
    with tab4:
        st.markdown("### 📚 Self-Regulated Learning Guide")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
                <div class="info-box">
                    <h4>📅 Before (Planning)</h4>
                    <ul>
                        <li>Assess your knowledge</li>
                        <li>Set clear goals</li>
                        <li>Allocate time wisely</li>
                        <li>Define success</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
                <div class="warning-box">
                    <h4>⚙️ During (Monitoring)</h4>
                    <ul>
                        <li>Track progress</li>
                        <li>Check quality</li>
                        <li>Manage time</li>
                        <li>Adapt strategy</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
                <div class="success-box">
                    <h4>🔍 After (Reflection)</h4>
                    <ul>
                        <li>Analyze performance</li>
                        <li>Identify gaps</li>
                        <li>Transfer learning</li>
                        <li>Plan improvement</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        st.divider()

        # Phase Tips
        st.markdown("### 🎯 Current Phase Tips")

        phase_tips = {
            "phase_a_concept": [
                "Generate quantity before quality",
                "Think about extreme users",
                "Challenge assumptions",
                "Focus on problems, not solutions"
            ],
            "phase_b_validation": [
                "Define segments by needs, not demographics",
                "Look for unmet needs",
                "Design low-cost tests",
                "Set measurable metrics"
            ],
            "phase_c_competition": [
                "Consider indirect competitors",
                "Find white space",
                "Make positioning clear",
                "Identify defensible advantages"
            ],
            "final_review": [
                "Check rubric alignment",
                "Ensure completeness",
                "Polish communication",
                "Final quality check"
            ]
        }

        current_tips = phase_tips.get(st.session_state.current_phase, phase_tips["phase_a_concept"])

        for tip in current_tips:
            st.info(f"💡 {tip}")

        st.divider()

        # GPT-4o Info
        st.markdown("### 🤖 About GPT-4o Integration")
        st.info("""
        **Each agent is powered by GPT-4o** with specialized system prompts:
        
        - **Ideation Specialist**: Uses creativity frameworks (SCAMPER, Design Thinking)
        - **User Research Analyst**: Employs Jobs-to-be-Done and psychographic analysis
        - **Validation Expert**: Focuses on budget-conscious testing methods
        - **Competitive Strategist**: Analyzes market positioning and differentiation
        - **Metacognitive Coach**: Supports self-regulated learning strategies
        - **Time Keeper**: Monitors progress against 45-minute timeline
        - **Quality Checker**: Reviews against evaluation rubric
        - **Control Agent**: Coordinates multi-agent responses
        
        The system intelligently routes your queries to the most relevant agents based on context and keywords.
        """)

if __name__ == "__main__":
    main()
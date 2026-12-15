# Ollamaps — Future Roadmap

> A living document for future ideas, confirmed plans, and the long-term direction of Ollamaps.
> This is a planning document, not a promise that every idea will ship on a specific date.

---

## 1. Core Vision

Ollamaps originally started with a specific goal:

**Make local image and video AI models easy, optimized, user-friendly, and practical to run.**

The primary focus is especially on image generation, while also making video-generation models more accessible.

Key principles:

- Make local AI generation easier to set up and use.
- Improve performance and resource efficiency.
- Make the experience friendly to users, including people with limited hardware.
- Reduce unnecessary complexity in model installation and configuration.
- Keep the core image/video-generation mission ahead of secondary features.

**Priority rule:** The core product comes first. New tabs and experimental features must not distract from improving the main AI-generation experience.

> Not built for popularity. Built because it needed to exist.

---

## 2. Confirmed New Year Update Ideas

The following ideas are confirmed as part of the planned New Year update. Their exact implementation and release date have not been decided yet.

### 🐾 Pet Studio

A feature for creating and running desktop pets powered by local or cloud models.

Planned ideas:

- Run a desktop pet using a local model or a cloud model.
- Let users provide a single image as the pet's appearance.
- Let users upload animations, such as idle, walking, or jumping.
- Experiment with AI-generated animations.

**AI Animation status: Experimental / Beta idea**

AI-generated animation may be difficult to make reliable, especially when transparent backgrounds and consistent character frames are required. It may remain in Beta, be postponed, or be removed if the results are not good enough.

The basic Pet Studio idea should not depend on AI animation being successful.

### 🏫 Classroom

A live classroom simulation in which AI models take on different school roles and interact.

Planned roles:

- Class President
- Teacher
- Student on Duty
- Student

Important concept:

- The user does not continuously provide prompts to direct every interaction.
- The models act according to their assigned roles and the classroom setup.
- The experience should show the classroom's activity live.

**Technical concern: resource usage**

Classroom may place a significant load on the computer. A resource-protection system is therefore an important consideration:

- Monitor GPU, VRAM, RAM, and relevant system load.
- Estimate whether starting another model or task could overwhelm the system.
- Warn the user when resource limits may be reached.
- Avoid starting work that is likely to make the application or system unstable.

The detailed architecture, model orchestration, and resource limits are not decided yet.

---

## 3. New Year Seasonal Theme

The application may receive a special visual decoration during the New Year period.

Ideas:

- Seasonal colors and decorations.
- Snowfall or other subtle visual effects.
- Special loading screen.
- Small seasonal surprises or Easter eggs.
- Optional seasonal decorations for desktop pets.

The seasonal theme is intended to be special to the New Year period, rather than a permanent redesign.

**Release date is undecided:**
- December 31
- January 1
- January 1 at 00:00

No exact release date has been committed to.

---

## 4. Planned Application Tabs

These are ideas for expanding Ollamaps. Their detailed behavior and implementation are still being planned.

### 🦙 Llamas

A character-creation and interaction experience, inspired by products such as Character.AI and Gems.

Possible capabilities:

- Create custom AI characters.
- Set a character's name and personality.
- Configure character instructions.
- Choose a local or cloud model.
- Connect a character to its own memory.

### 🎮 Playground

A place to experiment with models and interactive AI features.

The exact scope is not decided yet.

### 🌐 Community

A place for users to discover or share community content, such as characters or configurations.

A continuously running, self-hosted service may be too expensive or impractical. A different hosting or distribution approach will be explored.

### 🧠 Memory

A place to manage memory used by models or characters.

The relationship between character memory, model conversations, and shared memory still needs to be designed.

### 📊 Monitor

A system-monitoring area.

Possible information:

- CPU usage
- GPU usage
- RAM usage
- VRAM usage
- Model resource consumption

Monitor may also support the resource-protection needs of Classroom.

### 🧩 Models

The new name for the previously considered **Model Lab** tab.

A dedicated area for working with and exploring models. Its exact feature set is not decided yet.

---

## 5. Long-Term Product Priorities

When deciding what to work on, use this order as a guideline:

1. Improve local image-generation support.
2. Improve local video-generation support.
3. Improve optimization and hardware compatibility.
4. Improve installation, setup, and general usability.
5. Develop secondary experiences such as Pet Studio, Classroom, and Llamas.

This is a priority guideline, not a fixed development schedule.

---

## 6. Development Philosophy

- Ollamaps should not be developed only to gain GitHub stars or popularity.
- The project should not be deleted merely because it receives little attention.
- Even if development becomes less active, the intention is to keep the project available and continue updating it when possible.
- New features should support or complement the main vision.
- Experimental features should be allowed to remain experimental, be postponed, or be removed if they do not work well.
- Do not promise release dates before the implementation is understood.

**The main idea matters more than the number of new features.**

---

## 7. Open Questions

These are intentionally unanswered. Decide them during planning, not by guessing now.

- What is the technical architecture of Pet Studio?
- Which animation formats will Pet Studio support?
- What are the practical limits of AI Animation?
- How will Classroom coordinate multiple models?
- How will Classroom prevent runaway conversations and excessive resource use?
- What will be the hosting/distribution approach for Community?
- How will Llamas, Memory, and Models integrate?
- What exactly will Playground contain?
- What will the final New Year release date be?

---

*Last updated: December 2026*

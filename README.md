## Seeing the VLM Leaderboard at Scale

**Live website:** [https://alinadevkota.github.io/VLM_leaderboard_viz/](https://alinadevkota.github.io/VLM_leaderboard_viz/)

This project is an interactive web-based data visualization created for a Big Data Engineering course. It visualizes Vision-Language Model (VLM) leaderboard data from the OpenCompass/OpenVLM leaderboard and turns raw benchmark tables into a story-driven dashboard.

Instead of only showing which model ranks first, the website helps users explore how different VLMs perform across multiple visual skill categories, including general visual question answering, OCR, chart/document understanding, spatial reasoning, math/science reasoning, and multimodal knowledge.

The project includes a Python data-generation script that downloads leaderboard data, cleans benchmark scores, groups them into audience-friendly categories, and exports website-ready files such as `data.csv`, `timeline.csv`, `family_summary.json`, and `details.json`.
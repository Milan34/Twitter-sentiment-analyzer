document.addEventListener("DOMContentLoaded", function () {
    const checkBtn = document.getElementById("check-btn");

    checkBtn.addEventListener("click", async function () {
        const selectedTweet = document.getElementById("tweet-selector").value;

        if (!selectedTweet) {
            alert("Please enter a tweet before analyzing.");
            return;
        }

        // Fetch Sentiment Analysis Result
        const response = await fetch('/analyze_sentiment', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ tweet: selectedTweet })
        });

        if (!response.ok) {
            console.error('Error with fetch:', response);
            return;
        }

        const result = await response.json();

        // Update Sentiment Result Section
        const resultDiv = document.getElementById("sentiment-result");
        resultDiv.innerHTML = `
            <div class="sentiment-box">
                <h3>Sentiment Analysis Result</h3>
                <p><strong>Sentiment:</strong> ${result.sentiment}</p>
                <p class="${result.sentiment === 'Spam' ? 'spam' : 'ham'}">
                    ${result.sentiment === 'Spam' ? '🚨 This tweet is spam' : '✅ This tweet is safe'}
                </p>
                <p><strong>Positive:</strong> ${result.positive}%</p>
                <p><strong>Negative:</strong> ${result.negative}%</p>
                <p><strong>Neutral:</strong> ${result.neutral}%</p>
                <div class="emoji">${result.emoji}</div>
            </div>
        `;

        // Apply Smooth Fade-In Effect
        resultDiv.style.animation = "fadeIn 0.5s ease-in-out";

        // Update Pie Chart Image
        const pieChart = document.getElementById("pie-chart-img");
        pieChart.src = "static/sentiment_chart.png";
        pieChart.style.display = "block";
    });
});



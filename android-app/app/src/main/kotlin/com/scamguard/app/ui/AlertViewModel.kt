package com.scamguard.app.ui

import androidx.lifecycle.ViewModel
import com.scamguard.app.BuildConfig
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

data class AlertUiState(
    val isHighRisk: Boolean = false,
    /** Most recent voice score from the server (0 = real, 1 = likely AI-generated); null until the first one. */
    val lastScore: Float? = null,
    /** Live microphone loudness, 0..1 (about 0.3-0.8 for normal speech, near 0 for silence). */
    val micLevel: Float = 0f,
    val statusMessage: String = "ScamGuard is monitoring",
) {
    val safetyThreshold: Float = BuildConfig.SAFETY_THRESHOLD
}

class AlertViewModel : ViewModel() {

    private val _uiState = MutableStateFlow(AlertUiState())
    val uiState: StateFlow<AlertUiState> = _uiState.asStateFlow()

    fun onAnomalyScore(score: Float) {
        val isHigh = score >= _uiState.value.safetyThreshold
        _uiState.update { current ->
            current.copy(
                isHighRisk = isHigh,
                lastScore = score,
                statusMessage = if (isHigh) {
                    "Anomaly score: $score"
                } else {
                    "ScamGuard is monitoring"
                },
            )
        }
    }

    fun onMicLevel(level: Float) {
        _uiState.update { it.copy(micLevel = level) }
    }

    fun reset() {
        _uiState.value = AlertUiState()
    }
}
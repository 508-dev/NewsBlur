package com.newsblur.preference

import android.content.SharedPreferences
import com.newsblur.util.PrefConstants
import io.mockk.every
import io.mockk.mockk
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class AskAiModelPreferencesTest {
    private val values = mutableMapOf<String, Any>()
    private val editor =
        mockk<SharedPreferences.Editor>(relaxed = true).apply {
            every { putString(any(), any()) } answers {
                values[firstArg()] = secondArg<String>()
                this@apply
            }
        }
    private val preferences =
        mockk<SharedPreferences> {
            every { getString(any(), any()) } answers { values[firstArg()] as? String ?: secondArg() }
            every { edit() } returns editor
        }
    private val repo = PrefsRepo(preferences, mockk(relaxed = true))

    @Test
    fun askAiModelSelectionIsScopedToServerAndAccount() {
        values[PrefConstants.PREF_CUSTOM_SERVER] = "https://one.example"
        values[PrefConstants.USER_USERNAME] = "alice"
        repo.setAskAiModel("qwen36")
        assertEquals("qwen36", repo.getAskAiModel())

        values[PrefConstants.USER_USERNAME] = "bob"
        assertNull(repo.getAskAiModel())
        repo.setAskAiModel("qwen38")

        values[PrefConstants.USER_USERNAME] = "alice"
        assertEquals("qwen36", repo.getAskAiModel())
        values[PrefConstants.PREF_CUSTOM_SERVER] = "https://two.example"
        assertNull(repo.getAskAiModel())

        values[PrefConstants.PREF_CUSTOM_SERVER] = "https://one.example"
        values[PrefConstants.USER_USERNAME] = "bob"
        assertEquals("qwen38", repo.getAskAiModel())
    }
}

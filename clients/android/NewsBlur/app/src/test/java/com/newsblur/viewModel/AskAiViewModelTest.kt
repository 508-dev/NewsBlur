package com.newsblur.viewModel

import com.newsblur.MainDispatcherRule
import com.newsblur.askai.AskAiMessage
import com.newsblur.askai.AskAiProvider
import com.newsblur.askai.AskAiQuestionType
import com.newsblur.askai.AskAiResponseBlock
import com.newsblur.network.AskAiApi
import com.newsblur.network.AskAiQuestionRequest
import com.newsblur.network.NewsBlurSocketClient
import com.newsblur.network.domain.AskAiQuestionResponse
import com.newsblur.network.domain.AskAiTranscriptionResponse
import com.newsblur.preference.PrefsRepo
import io.mockk.every
import io.mockk.just
import io.mockk.mockk
import io.mockk.runs
import io.mockk.slot
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.verify
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.test.runCurrent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.Before
import java.io.File

@OptIn(ExperimentalCoroutinesApi::class)
class AskAiViewModelTest {
    @get:Rule
    val dispatcherRule = MainDispatcherRule()

    private val askAiApi = mockk<AskAiApi>()
    private val prefsRepo = mockk<PrefsRepo>()
    private val socketClient = mockk<NewsBlurSocketClient>(relaxed = true)

    @Before
    fun setupServer() {
        every { prefsRepo.getCustomServer() } returns null
        coEvery { askAiApi.getModels() } returns null
    }

    @Test
    fun firstResponseMayTakeNinetySecondsEvenAfterStart() = runTest {
        val startHandler = slot<(Any?) -> Unit>()
        every { prefsRepo.getAskAiModel() } returns null
        every { prefsRepo.isShowAskAi() } returns true
        every { prefsRepo.getIsArchive() } returns false
        every { prefsRepo.getIsPro() } returns false
        every { prefsRepo.getUserName() } returns "reader"
        every { socketClient.subscribe("ask_ai:start", capture(startHandler)) } just runs
        coEvery { askAiApi.sendQuestion(any()) } returns AskAiQuestionResponse(code = 1)
        val viewModel = AskAiViewModel(askAiApi, prefsRepo, socketClient).apply { ioDispatcher = dispatcherRule.dispatcher }
        viewModel.initialize("story", "Title")
        viewModel.sendQuestion(AskAiQuestionType.BULLETS)
        runCurrent()
        startHandler.captured(mapOf("story_hash" to "story", "request_id" to viewModel.uiState.value.currentRequestId))
        dispatcherRule.dispatcher.scheduler.advanceTimeBy(89_000)
        runCurrent()
        assertTrue(viewModel.uiState.value.isStreaming)
        dispatcherRule.dispatcher.scheduler.advanceTimeBy(1_001)
        runCurrent()
        assertEquals("Request timed out", viewModel.uiState.value.errorMessage)
    }

    @Test
    fun delayedModelListDoesNotOverwriteNewSelection() = runTest {
        val result = CompletableDeferred<List<AskAiProvider>?>()
        coEvery { askAiApi.getModels() } coAnswers { result.await() }
        every { prefsRepo.getAskAiModel() } returns null
        every { prefsRepo.isShowAskAi() } returns true
        every { prefsRepo.getIsArchive() } returns false
        every { prefsRepo.getIsPro() } returns false
        every { prefsRepo.getUserName() } returns "reader"
        every { prefsRepo.setAskAiModel(any()) } just runs
        val viewModel = AskAiViewModel(askAiApi, prefsRepo, socketClient).apply { ioDispatcher = dispatcherRule.dispatcher }
        viewModel.initialize("story", "Title")
        runCurrent()
        viewModel.selectModel(AskAiProvider.OPENAI)
        result.complete(listOf(AskAiProvider.ANTHROPIC.copy(isDefault = true), AskAiProvider.OPENAI))
        runCurrent()
        assertEquals(AskAiProvider.OPENAI.rawValue, viewModel.uiState.value.selectedModel.rawValue)
    }

    @Test
    fun sendQuestionCompletesStreamingConversation() =
        runTest {
            val startHandler = slot<(Any?) -> Unit>()
            val chunkHandler = slot<(Any?) -> Unit>()
            val completeHandler = slot<(Any?) -> Unit>()
            val usageHandler = slot<(Any?) -> Unit>()
            val errorHandler = slot<(Any?) -> Unit>()

            every { prefsRepo.getAskAiModel() } returns AskAiProvider.ANTHROPIC.rawValue
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "sclay"
            every { prefsRepo.setAskAiModel(any()) } just runs
            every { socketClient.subscribe("ask_ai:start", capture(startHandler)) } just runs
            every { socketClient.subscribe("ask_ai:chunk", capture(chunkHandler)) } just runs
            every { socketClient.subscribe("ask_ai:complete", capture(completeHandler)) } just runs
            every { socketClient.subscribe("ask_ai:usage", capture(usageHandler)) } just runs
            every { socketClient.subscribe("ask_ai:error", capture(errorHandler)) } just runs
            coEvery { askAiApi.sendQuestion(any()) } returns AskAiQuestionResponse(code = 1, message = "Processing question")

            val viewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }
            viewModel.initialize(storyHash = "story-hash", storyTitle = "Atlassian story")
            viewModel.sendQuestion(AskAiQuestionType.BULLETS)
            advanceUntilIdle()

            val requestId = viewModel.uiState.value.currentRequestId
            startHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to requestId,
                ),
            )
            chunkHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to requestId,
                    "chunk" to "First chunk. ",
                ),
            )
            chunkHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to requestId,
                    "chunk" to "Second chunk.",
                ),
            )
            completeHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to requestId,
                ),
            )
            usageHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to requestId,
                    "message" to "You have 0 Ask AI requests remaining this week.",
                ),
            )
            advanceUntilIdle()

            val state = viewModel.uiState.value
            assertTrue(state.hasAskedQuestion)
            assertTrue(state.isComplete)
            assertFalse(state.isStreaming)
            assertEquals("You have 0 Ask AI requests remaining this week.", state.usageMessage)
            assertEquals(
                listOf(
                    AskAiResponseBlock(
                        questionText = "Summarize in bullet points",
                        model = AskAiProvider.ANTHROPIC,
                        responseText = "First chunk. Second chunk.",
                        isFollowUp = false,
                    ),
                ),
                state.completedBlocks,
            )
        }

    @Test
    fun sendQuestionShowsImmediateApiError() =
        runTest {
            every { prefsRepo.getAskAiModel() } returns AskAiProvider.ANTHROPIC.rawValue
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "sclay"
            every { prefsRepo.setAskAiModel(any()) } just runs
            every { socketClient.subscribe(any(), any()) } just runs
            coEvery { askAiApi.sendQuestion(any()) } returns
                AskAiQuestionResponse(code = -1, message = "You've used your Ask AI request this week.")

            val viewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }
            viewModel.initialize(storyHash = "story-hash", storyTitle = "Atlassian story")
            viewModel.sendQuestion(AskAiQuestionType.CONTEXT)
            advanceUntilIdle()

            val state = viewModel.uiState.value
            assertFalse(state.isStreaming)
            assertEquals("You've used your Ask AI request this week.", state.errorMessage)
        }

    @Test
    fun streamingTimeoutReportsInterruptedResponse() =
        runTest {
            val chunkHandler = slot<(Any?) -> Unit>()

            every { prefsRepo.getAskAiModel() } returns AskAiProvider.ANTHROPIC.rawValue
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "sclay"
            every { prefsRepo.setAskAiModel(any()) } just runs
            every { socketClient.subscribe("ask_ai:start", any()) } just runs
            every { socketClient.subscribe("ask_ai:chunk", capture(chunkHandler)) } just runs
            every { socketClient.subscribe("ask_ai:complete", any()) } just runs
            every { socketClient.subscribe("ask_ai:usage", any()) } just runs
            every { socketClient.subscribe("ask_ai:error", any()) } just runs
            coEvery { askAiApi.sendQuestion(any()) } returns AskAiQuestionResponse(code = 1, message = "Processing question")

            val viewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }
            viewModel.initialize(storyHash = "story-hash", storyTitle = "Atlassian story")
            viewModel.sendQuestion(AskAiQuestionType.ARGUMENTS)
            advanceUntilIdle()

            chunkHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to viewModel.uiState.value.currentRequestId,
                    "chunk" to "The main argument is margin pressure.",
                ),
            )

            dispatcherRule.dispatcher.scheduler.advanceTimeBy(20_001L)
            advanceUntilIdle()

            val state = viewModel.uiState.value
            assertFalse(state.isComplete)
            assertFalse(state.isStreaming)
            assertTrue(state.completedBlocks.isEmpty())
            assertEquals("Stream interrupted", state.errorMessage)
            assertEquals("The main argument is margin pressure.", state.currentResponseText)
        }

    @Test
    fun reaskWithModelResendsPreviousCustomQuestion() =
        runTest {
            val completeHandler = slot<(Any?) -> Unit>()
            val requests = mutableListOf<AskAiQuestionRequest>()

            every { prefsRepo.getAskAiModel() } returns AskAiProvider.ANTHROPIC.rawValue
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "sclay"
            every { prefsRepo.setAskAiModel(any()) } just runs
            every { socketClient.subscribe("ask_ai:start", any()) } just runs
            every { socketClient.subscribe("ask_ai:chunk", any()) } just runs
            every { socketClient.subscribe("ask_ai:complete", capture(completeHandler)) } just runs
            every { socketClient.subscribe("ask_ai:usage", any()) } just runs
            every { socketClient.subscribe("ask_ai:error", any()) } just runs
            coEvery { askAiApi.sendQuestion(capture(requests)) } returns AskAiQuestionResponse(code = 1, message = "Processing question")

            val viewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }
            viewModel.initialize(storyHash = "story-hash", storyTitle = "Atlassian story")
            viewModel.updateCustomQuestion("What changed in the leadership team?")
            viewModel.sendFollowUp()
            advanceUntilIdle()

            completeHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to viewModel.uiState.value.currentRequestId,
                ),
            )
            advanceUntilIdle()

            viewModel.reaskWithModel(AskAiProvider.GOOGLE)
            advanceUntilIdle()

            assertEquals(2, requests.size)
            assertEquals("What changed in the leadership team?", requests[0].customQuestion)
            assertEquals("What changed in the leadership team?", requests[1].customQuestion)
            assertTrue(requests[0].conversationHistory.isEmpty())
            assertTrue(requests[1].conversationHistory.isEmpty())
            assertEquals(AskAiProvider.GOOGLE.rawValue, requests[1].model)
            coVerify(exactly = 2) { askAiApi.sendQuestion(any()) }
        }

    @Test
    fun sendFollowUpAppendsLatestUserMessageToConversationHistory() =
        runTest {
            val completeHandler = slot<(Any?) -> Unit>()
            val chunkHandler = slot<(Any?) -> Unit>()
            val requests = mutableListOf<AskAiQuestionRequest>()

            every { prefsRepo.getAskAiModel() } returns AskAiProvider.ANTHROPIC.rawValue
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "sclay"
            every { prefsRepo.setAskAiModel(any()) } just runs
            every { socketClient.subscribe("ask_ai:start", any()) } just runs
            every { socketClient.subscribe("ask_ai:chunk", capture(chunkHandler)) } just runs
            every { socketClient.subscribe("ask_ai:complete", capture(completeHandler)) } just runs
            every { socketClient.subscribe("ask_ai:usage", any()) } just runs
            every { socketClient.subscribe("ask_ai:error", any()) } just runs
            coEvery { askAiApi.sendQuestion(capture(requests)) } returns AskAiQuestionResponse(code = 1, message = "Processing question")

            val viewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }
            viewModel.initialize(storyHash = "story-hash", storyTitle = "Atlassian story")
            viewModel.sendQuestion(AskAiQuestionType.SENTENCE)
            advanceUntilIdle()

            chunkHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to viewModel.uiState.value.currentRequestId,
                    "chunk" to "Initial answer.",
                ),
            )
            completeHandler.captured(
                mapOf(
                    "story_hash" to "story-hash",
                    "request_id" to viewModel.uiState.value.currentRequestId,
                ),
            )
            advanceUntilIdle()

            viewModel.updateCustomQuestion("What else matters here?")
            viewModel.sendFollowUp()
            advanceUntilIdle()

            assertEquals(2, requests.size)
            assertEquals(emptyList<AskAiMessage>(), requests[0].conversationHistory)
            assertEquals(
                listOf(
                    AskAiMessage(role = "assistant", content = "Initial answer."),
                    AskAiMessage(role = "user", content = "What else matters here?"),
                ),
                requests[1].conversationHistory,
            )
        }

    @Test
    fun sendQuestionCallsApiOffMainThread() =
        runTest {
            val apiThread = CompletableDeferred<Thread>()

            every { prefsRepo.getAskAiModel() } returns AskAiProvider.ANTHROPIC.rawValue
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "sclay"
            every { prefsRepo.setAskAiModel(any()) } just runs
            every { socketClient.subscribe(any(), any()) } just runs

            val dispatchCheckingApi =
                object : AskAiApi {
                    override suspend fun sendQuestion(request: AskAiQuestionRequest): AskAiQuestionResponse {
                        apiThread.complete(Thread.currentThread())
                        return AskAiQuestionResponse(code = 1, message = "Processing question")
                    }

                    override suspend fun transcribeAudio(file: File): AskAiTranscriptionResponse =
                        AskAiTranscriptionResponse(code = 1, text = "transcribed")
                }

            val testThread = Thread.currentThread()
            val viewModel = AskAiViewModel(dispatchCheckingApi, prefsRepo, socketClient)
            viewModel.initialize(storyHash = "story-hash", storyTitle = "Atlassian story")
            viewModel.sendQuestion(AskAiQuestionType.BULLETS)
            advanceUntilIdle()

            assertNotSame(testThread, apiThread.await())
        }

    @Test
    fun savedOpaqueModelSurvivesPendingDiscoveryAndLegacyFailure() =
        runTest {
            val discovery = CompletableDeferred<List<AskAiProvider>?>()
            val requests = mutableListOf<AskAiQuestionRequest>()
            coEvery { askAiApi.getModels() } coAnswers { discovery.await() }
            coEvery { askAiApi.sendQuestion(capture(requests)) } returns AskAiQuestionResponse(code = 1)
            every { prefsRepo.getAskAiModel() } returns "qwen38"
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "reader"
            every { socketClient.subscribe(any(), any()) } just runs
            val viewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }

            viewModel.initialize("story", "Title")
            runCurrent()
            viewModel.sendQuestion(AskAiQuestionType.BULLETS)
            runCurrent()
            assertEquals("qwen38", requests.single().model)

            discovery.complete(null)
            runCurrent()
            viewModel.sendQuestion(AskAiQuestionType.BULLETS)
            runCurrent()
            assertEquals(listOf("qwen38", "qwen38"), requests.map { it.model })
        }

    @Test
    fun legacyFailureKeepsBuiltinsButAuthoritativeEmptyListDoesNot() =
        runTest {
            every { prefsRepo.getAskAiModel() } returns null
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "reader"
            every { socketClient.subscribe(any(), any()) } just runs
            val legacyViewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }
            legacyViewModel.initialize("story", "Title")
            runCurrent()
            assertEquals(AskAiProvider.entries, legacyViewModel.uiState.value.availableModels)

            coEvery { askAiApi.getModels() } returns emptyList()
            val emptyViewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }
            emptyViewModel.initialize("story", "Title")
            runCurrent()
            assertTrue(emptyViewModel.uiState.value.availableModels.isEmpty())
        }

    @Test
    fun vanishedSavedModelResolvesToAdvertisedServerDefault() =
        runTest {
            val local = AskAiProvider("local", "Local", "Local", "openai_compatible", 0xFF526A83, isDefault = true)
            coEvery { askAiApi.getModels() } returns listOf(local, AskAiProvider.OPENAI)
            every { prefsRepo.getAskAiModel() } returns "vanished-local"
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "reader"
            every { socketClient.subscribe(any(), any()) } just runs
            val viewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }

            viewModel.initialize("story", "Title")
            runCurrent()

            assertEquals("local", viewModel.uiState.value.selectedModel.rawValue)
            assertEquals(listOf(local, AskAiProvider.OPENAI), viewModel.uiState.value.availableModels)
        }

    @Test
    fun warmupRunsOnlyForModelsThatAdvertiseIt() =
        runTest {
            val plain = AskAiProvider("plain", "Plain", "Plain", "openai_compatible", 0xFF526A83, isDefault = true)
            val warm = plain.copy(rawValue = "warm", displayName = "Warm", shortName = "Warm", warmup = true)
            coEvery { askAiApi.getModels() } returns listOf(plain, warm)
            coEvery { askAiApi.warmup(any()) } just runs
            every { prefsRepo.getAskAiModel() } returns "plain"
            every { prefsRepo.setAskAiModel(any()) } just runs
            every { prefsRepo.isShowAskAi() } returns true
            every { prefsRepo.getIsArchive() } returns false
            every { prefsRepo.getIsPro() } returns false
            every { prefsRepo.getUserName() } returns "reader"
            every { socketClient.subscribe(any(), any()) } just runs
            val viewModel =
                AskAiViewModel(askAiApi, prefsRepo, socketClient).apply {
                    ioDispatcher = dispatcherRule.dispatcher
                }

            viewModel.initialize("story", "Title")
            runCurrent()
            coVerify(exactly = 0) { askAiApi.warmup(any()) }

            viewModel.selectModel(warm)
            runCurrent()
            coVerify(exactly = 1) { askAiApi.warmup("warm") }

            viewModel.selectModel(plain)
            runCurrent()
            coVerify(exactly = 1) { askAiApi.warmup(any()) }
        }
}

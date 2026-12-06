package com.newsblur.network

import com.google.gson.Gson
import io.mockk.coEvery
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AskAiApiImplTest {
    private val network = mockk<NetworkClient>()
    private val response = mockk<APIResponse>()
    private val api = AskAiApiImpl(Gson(), network)

    @Test
    fun legacyErrorsAndAuthoritativeEmptyListsRemainDistinct() =
        runTest {
            every { response.isError } returns true
            every { response.responseBody } returns null
            coEvery { network.get(any<String>()) } returns response
            assertNull(api.getModels())

            every { response.isError } returns false
            every { response.responseBody } returns """{"code":1,"models":[]}"""
            assertEquals(emptyList<Nothing>(), api.getModels())
        }

    @Test
    fun discoveryParsesOpaqueKeysAndWarmupMetadata() =
        runTest {
            every { response.isError } returns false
            every { response.responseBody } returns
                """{"code":1,"models":[{"key":"qwen36","display_name":"Local Qwen","vendor":"openai_compatible","is_default":true,"warmup":true}]}"""
            coEvery { network.get(any<String>()) } returns response

            val model = api.getModels()!!.single()
            assertEquals("qwen36", model.rawValue)
            assertEquals("Local Qwen", model.displayName)
            assertEquals("openai_compatible", model.providerName)
            assertTrue(model.isDefault)
            assertTrue(model.warmup)
        }
}

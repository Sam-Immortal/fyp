package com.scamguard.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.scamguard.app.R
import com.scamguard.app.auth.AuthState
import com.scamguard.app.network.ApiClient
import com.scamguard.app.network.LoginRequest
import com.scamguard.app.network.LoginResponse
import com.scamguard.app.network.RegisterRequest
import com.scamguard.app.network.RegisterResponse
import retrofit2.Call
import retrofit2.Callback
import retrofit2.Response

/** Switches between the login and registration screens while the user is signed out. */
@Composable
fun AuthScreen() {
    var showRegister by remember { mutableStateOf(false) }
    if (showRegister) {
        RegisterScreen(onSwitchToLogin = { showRegister = false })
    } else {
        LoginScreen(onLoginSuccess = { }, onSwitchToRegister = { showRegister = true })
    }
}

@Composable
fun RegisterScreen(onSwitchToLogin: () -> Unit) {
    var fullName by remember { mutableStateOf("") }
    var email by remember { mutableStateOf("") }
    var password by remember { mutableStateOf("") }
    var confirm by remember { mutableStateOf("") }
    var errorMessage by remember { mutableStateOf<String?>(null) }
    var isLoading by remember { mutableStateOf(false) }

    val api = ApiClient.createApi()

    val errName = stringResource(R.string.register_err_name)
    val errEmail = stringResource(R.string.register_err_email)
    val errShort = stringResource(R.string.register_err_password_short)
    val errMismatch = stringResource(R.string.register_err_password_mismatch)
    val errExists = stringResource(R.string.register_err_exists)
    val errGenericFormat = stringResource(R.string.register_err_generic)
    val errNetworkFormat = stringResource(R.string.network_error)
    val okLoginFailed = stringResource(R.string.register_ok_login_failed)

    val handleRegister = handleRegister@{
        val cleanEmail = email.trim()
        val cleanName = fullName.trim()
        // Same rules as the backend (RegisterRequest): name 1+, password 8-128 chars, valid email.
        errorMessage = when {
            cleanName.isEmpty() -> errName
            !android.util.Patterns.EMAIL_ADDRESS.matcher(cleanEmail).matches() -> errEmail
            password.length < 8 -> errShort
            password.length > 128 -> errShort
            password != confirm -> errMismatch
            else -> null
        }
        if (errorMessage != null) return@handleRegister

        isLoading = true
        api.register(RegisterRequest(cleanEmail, password, cleanName))
            .enqueue(object : Callback<RegisterResponse> {
                override fun onResponse(
                    call: Call<RegisterResponse>,
                    response: Response<RegisterResponse>,
                ) {
                    if (!response.isSuccessful) {
                        isLoading = false
                        errorMessage = when (response.code()) {
                            409 -> errExists
                            else -> errGenericFormat.format(response.code())
                        }
                        return
                    }
                    // Account created: sign in automatically with the same credentials.
                    api.login(LoginRequest(cleanEmail, password))
                        .enqueue(object : Callback<LoginResponse> {
                            override fun onResponse(
                                call: Call<LoginResponse>,
                                response: Response<LoginResponse>,
                            ) {
                                isLoading = false
                                val body = response.body()
                                if (response.isSuccessful && body != null) {
                                    AuthState.setTokens(body.access_token, body.refresh_token)
                                } else {
                                    errorMessage = okLoginFailed
                                    onSwitchToLogin()
                                }
                            }

                            override fun onFailure(call: Call<LoginResponse>, t: Throwable) {
                                isLoading = false
                                errorMessage = okLoginFailed
                                onSwitchToLogin()
                            }
                        })
                }

                override fun onFailure(call: Call<RegisterResponse>, t: Throwable) {
                    isLoading = false
                    errorMessage = errNetworkFormat.format(t.message ?: "Unknown error")
                }
            })
    }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Spacer(modifier = Modifier.size(32.dp))

        Text(
            text = stringResource(R.string.register_title),
            style = MaterialTheme.typography.headlineLarge,
            fontSize = 32.sp,
        )
        Text(
            text = stringResource(R.string.register_subtitle),
            style = MaterialTheme.typography.bodyLarge,
            modifier = Modifier.padding(horizontal = 24.dp),
        )

        Spacer(modifier = Modifier.size(8.dp))

        OutlinedTextField(
            value = fullName,
            onValueChange = { fullName = it },
            label = { Text(stringResource(R.string.full_name_hint)) },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp),
            singleLine = true,
        )
        OutlinedTextField(
            value = email,
            onValueChange = { email = it },
            label = { Text(stringResource(R.string.email_hint)) },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp),
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Email),
        )
        OutlinedTextField(
            value = password,
            onValueChange = { password = it },
            label = { Text(stringResource(R.string.password_hint)) },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp),
            visualTransformation = PasswordVisualTransformation(),
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
        )
        OutlinedTextField(
            value = confirm,
            onValueChange = { confirm = it },
            label = { Text(stringResource(R.string.confirm_password_hint)) },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp),
            visualTransformation = PasswordVisualTransformation(),
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
        )

        errorMessage?.let { msg ->
            Text(
                text = msg,
                color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.padding(horizontal = 24.dp),
            )
        }

        Button(
            onClick = { handleRegister() },
            enabled = !isLoading && fullName.isNotBlank() && email.isNotBlank() &&
                password.isNotEmpty() && confirm.isNotEmpty(),
            modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp),
        ) {
            if (isLoading) {
                CircularProgressIndicator(
                    modifier = Modifier.size(24.dp),
                    color = MaterialTheme.colorScheme.onPrimary,
                )
            } else {
                Text(stringResource(R.string.register_button), style = MaterialTheme.typography.labelLarge)
            }
        }

        TextButton(onClick = onSwitchToLogin, enabled = !isLoading) {
            Text(stringResource(R.string.go_to_login))
        }
        Spacer(modifier = Modifier.size(16.dp))
    }
}

@Composable
@Preview(showBackground = true)
fun RegisterScreenPreview() {
    RegisterScreen(onSwitchToLogin = {})
}

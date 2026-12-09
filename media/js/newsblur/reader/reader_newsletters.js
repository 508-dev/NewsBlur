NEWSBLUR.ReaderNewsletters = function (options) {
    var defaults = {
        'width': 800
    };

    this.options = $.extend({}, defaults, options);
    this.model = NEWSBLUR.assets;
    this.editing_id = null;
    this.mailboxes = [];
    this.runner();
};

NEWSBLUR.ReaderNewsletters.prototype = new NEWSBLUR.Modal;
NEWSBLUR.ReaderNewsletters.prototype.constructor = NEWSBLUR.ReaderNewsletters;

_.extend(NEWSBLUR.ReaderNewsletters.prototype, {

    runner: function () {
        this.make_modal();
        this.open_modal(_.bind(function () {
            $('.NB-newsletters-email').click();
            this.load_mailboxes();
        }, this));

        this.$modal.bind('click', $.rescope(this.handle_click, this));
    },

    make_modal: function () {
        var self = this;
        var domain = NEWSBLUR.Globals.newsletter_email_domain || 'newsletters.newsblur.com';
        var imap_address = NEWSBLUR.Globals.newsletter_imap_address || '';
        var email = imap_address || (NEWSBLUR.Globals.username + "-" + NEWSBLUR.Globals.secret_token + "@" + domain);
        this.mailboxes_enabled = NEWSBLUR.Globals.newsletter_imap_mailboxes_enabled === true;
        this.settings_mailboxes = NEWSBLUR.Globals.newsletter_imap_settings_mailboxes || [];

        var setup_instructions = [];
        if (imap_address) {
            // reader_newsletters.js: with an IMAP mailbox configured the address is a real
            // inbox NewsBlur polls, so the Gmail forwarding steps don't apply.
            setup_instructions.push($.make('p', gettext('Newsletters sent to this address are added to NewsBlur automatically. Subscribe to newsletters with this address, or forward them to it.')));
        } else {
            setup_instructions.push($.make('p', gettext('To read your email newsletters in NewsBlur, forward your newsletters to your custom email address shown above.')));
            // reader_newsletters.js: The bold Gmail menu labels translate separately, as Gmail shows them in its own language.
            setup_instructions.push($.make('p', interpolate(gettext("In Gmail, go to %(settings_menu)s and click on %(add_button)s. Add your custom NewsBlur email address."), {
                settings_menu: '<b>' + gettext('Settings &gt; Forwarding') + '</b>',
                add_button: '<b>' + _.escape(gettext('Add a forwarding address')) + '</b>'
            }, true)));
            setup_instructions.push($.make('p', gettext('Gmail will walk you through confirming the email address. You\'ll want to come back to NewsBlur and look for the confirmation email under the "Newsletters" folder.')));
            setup_instructions.push($.make('p', gettext('Next, create a filter with all of your newsletters so that they forward to the custom address on NewsBlur.')));
            setup_instructions.push($.make('img', { src: NEWSBLUR.Globals.MEDIA_URL + "/img/reader/newsletters_gmail.png", className: 'NB-newsletters-gmail' }));
        }

        this.$modal = $.make('div', { className: 'NB-modal-newsletters NB-modal' }, [
            $.make('h2', { className: 'NB-modal-title' }, [
                $.make('div', { className: 'NB-icon' }),
                gettext('Email Newsletters'),
                $.make('div', { className: 'NB-icon-dropdown' })
            ]),

            $.make('fieldset', [
                $.make('legend', gettext('Forwarding email address'))
            ]),
            $.make('div', { className: 'NB-newsletters-group' }, [
                $.make('input', { type: 'text', value: email, className: 'NB-newsletters-email' })
            ]),

            $.make('fieldset', [
                $.make('legend', gettext('Setup instructions'))
            ]),
            $.make('div', { className: 'NB-newsletters-group' }, setup_instructions)
        ]);

        if (this.mailboxes_enabled) {
            this.$modal.append($.make('fieldset', [
                $.make('legend', gettext('Your mailboxes'))
            ]));
            this.$modal.append($.make('div', { className: 'NB-newsletters-group NB-newsletters-mailboxes' }, [
                $.make('div', { className: 'NB-newsletters-mailbox-form' }),
                $.make('div', { className: 'NB-newsletters-mailbox-list' })
            ]));
            this.make_mailbox_form();
        }
    },

    make_mailbox_form: function () {
        var self = this;
        var $form = $.make('div', { className: 'NB-mailbox-fields' }, [
            $.make('input', { type: 'text', name: 'host', placeholder: gettext('IMAP server, e.g. imap.example.com'), className: 'NB-mailbox-host' }),
            $.make('input', { type: 'number', name: 'port', placeholder: '993', className: 'NB-mailbox-port' }),
            $.make('select', { name: 'security', className: 'NB-mailbox-security' }, [
                $.make('option', { value: 'ssl' }, 'SSL'),
                $.make('option', { value: 'starttls' }, 'STARTTLS')
            ]),
            $.make('input', { type: 'text', name: 'username', placeholder: gettext('Username'), className: 'NB-mailbox-username' }),
            $.make('input', { type: 'password', name: 'password', placeholder: gettext('Password'), className: 'NB-mailbox-password' }),
            $.make('input', { type: 'text', name: 'folder', placeholder: 'INBOX', className: 'NB-mailbox-folder' }),
            $.make('label', { className: 'NB-mailbox-mark-seen' }, [
                $.make('input', { type: 'checkbox', name: 'mark_seen' }),
                gettext('Mark imported mail as read')
            ]),
            $.make('input', { type: 'number', name: 'backfill_days', value: '7', min: '0', max: '30', className: 'NB-mailbox-backfill' }),
            $.make('div', { className: 'NB-mailbox-actions' }, [
                $.make('button', { type: 'button', className: 'NB-modal-submit-button NB-mailbox-save' }, gettext('Add mailbox')),
                $.make('button', { type: 'button', className: 'NB-modal-submit-grey NB-mailbox-test' }, gettext('Test connection'))
            ]),
            $.make('div', { className: 'NB-mailbox-error' })
        ]);
        this.$modal.find('.NB-newsletters-mailbox-form').html($form);
    },

    load_mailboxes: function () {
        var self = this;
        if (!this.mailboxes_enabled) return;
        $.ajax({
            url: '/newsletters/mailboxes/', type: 'GET', dataType: 'json'
        }).done(function (data) {
            self.mailboxes = (data && data.mailboxes) || [];
            self.render_mailboxes();
        });
    },

    render_mailboxes: function () {
        var self = this;
        var $list = this.$modal.find('.NB-newsletters-mailbox-list');
        $list.empty();

        _.each(this.mailboxes, function (mailbox) {
            $list.append(self.mailbox_row(mailbox));
        });
        _.each(this.settings_mailboxes, function (mailbox) {
            $list.append($.make('div', { className: 'NB-mailbox-row NB-mailbox-readonly' }, [
                $.make('span', { className: 'NB-mailbox-label' }, mailbox.address || (mailbox.username + '@' + mailbox.host)),
                $.make('span', { className: 'NB-mailbox-note' }, gettext('configured by the server admin'))
            ]));
        });
    },

    mailbox_row: function (mailbox) {
        var self = this;
        var status = mailbox.paused ? gettext('Paused')
            : (mailbox.last_error ? gettext('Error') : this.status_text(mailbox));
        return $.make('div', { className: 'NB-mailbox-row' }, [
            $.make('span', { className: 'NB-mailbox-label' }, mailbox.username + '@' + mailbox.host),
            $.make('span', { className: 'NB-mailbox-status' }, status),
            $.make('span', { className: 'NB-mailbox-actions' }, [
                $.make('button', { type: 'button', className: 'NB-mailbox-edit', 'data-id': mailbox.id }, gettext('Edit')),
                $.make('button', { type: 'button', className: 'NB-mailbox-pause', 'data-id': mailbox.id }, mailbox.paused ? gettext('Resume') : gettext('Pause')),
                $.make('button', { type: 'button', className: 'NB-mailbox-remove', 'data-id': mailbox.id }, gettext('Remove'))
            ])
        ]);
    },

    status_text: function (mailbox) {
        if (mailbox.last_success_at && mailbox.last_new_count != null) {
            return interpolate(gettext('last checked %(time)s, %(count)s new'), {
                time: mailbox.last_success_at,
                count: mailbox.last_new_count
            }, true);
        }
        if (mailbox.last_poll_at) {
            return interpolate(gettext('last checked %(time)s'), { time: mailbox.last_poll_at }, true);
        }
        return gettext('never checked');
    },

    // ===========
    // = Actions =
    // ===========

    handle_click: function (elem, e) {
        var self = this;

        $.targetIs(e, { tagSelector: '.NB-newsletters-email' }, function ($t, $p) {
            e.preventDefault();
            $t.select();
        });
        $.targetIs(e, { tagSelector: '.NB-mailbox-save' }, function ($t, $p) {
            e.preventDefault();
            self.save_mailbox();
        });
        $.targetIs(e, { tagSelector: '.NB-mailbox-test' }, function ($t, $p) {
            e.preventDefault();
            self.test_connection();
        });
        $.targetIs(e, { tagSelector: '.NB-mailbox-edit' }, function ($t, $p) {
            e.preventDefault();
            self.edit_mailbox($t.attr('data-id'));
        });
        $.targetIs(e, { tagSelector: '.NB-mailbox-pause' }, function ($t, $p) {
            e.preventDefault();
            self.toggle_pause($t.attr('data-id'));
        });
        $.targetIs(e, { tagSelector: '.NB-mailbox-remove' }, function ($t, $p) {
            e.preventDefault();
            if (confirm(gettext('Remove this mailbox? Your imported newsletters are kept.'))) {
                self.remove_mailbox($t.attr('data-id'));
            }
        });
    },

    form_data: function () {
        var data = {};
        var $form = this.$modal.find('.NB-mailbox-fields');
        data.host = $form.find('[name=host]').val();
        data.port = $form.find('[name=port]').val();
        data.security = $form.find('[name=security]').val();
        data.username = $form.find('[name=username]').val();
        data.password = $form.find('[name=password]').val();
        data.folder = $form.find('[name=folder]').val();
        data.mark_seen = $form.find('[name=mark_seen]').is(':checked') ? '1' : '0';
        data.backfill_days = $form.find('[name=backfill_days]').val();
        return data;
    },

    show_error: function (message) {
        this.$modal.find('.NB-mailbox-error').text(message || '');
    },

    save_mailbox: function () {
        var self = this;
        var data = this.form_data();
        var url = this.editing_id ? '/newsletters/mailboxes/update/' : '/newsletters/mailboxes/add/';
        if (this.editing_id) data.mailbox_id = this.editing_id;
        this.show_error('');
        $.ajax({
            url: url, type: 'POST', dataType: 'json',
            headers: { 'X-CSRFToken': $.cookie('csrftoken') },
            data: data
        }).done(function (response) {
            if (response.code === 1) {
                self.editing_id = null;
                self.$modal.find('.NB-mailbox-fields')[0].reset();
                self.load_mailboxes();
            } else {
                self.show_error(response.message || gettext('Could not save the mailbox.'));
            }
        }).fail(function () {
            self.show_error(gettext('Could not save the mailbox.'));
        });
    },

    test_connection: function () {
        var self = this;
        this.show_error('');
        $.ajax({
            url: '/newsletters/mailboxes/test/', type: 'POST', dataType: 'json',
            headers: { 'X-CSRFToken': $.cookie('csrftoken') },
            data: this.form_data()
        }).done(function (response) {
            self.show_error(response.message || '');
        }).fail(function () {
            self.show_error(gettext('Could not test the connection.'));
        });
    },

    edit_mailbox: function (id) {
        var self = this;
        var mailbox = _.find(this.mailboxes, function (m) { return m.id === id; });
        if (!mailbox) return;
        this.editing_id = id;
        var $form = this.$modal.find('.NB-mailbox-fields');
        $form.find('[name=host]').val(mailbox.host);
        $form.find('[name=port]').val(mailbox.port);
        $form.find('[name=security]').val(mailbox.security);
        $form.find('[name=username]').val(mailbox.username);
        $form.find('[name=password]').val('');
        $form.find('[name=folder]').val(mailbox.folder);
        $form.find('[name=mark_seen]').prop('checked', mailbox.mark_seen);
        $form.find('[name=backfill_days]').val(mailbox.backfill_days);
        this.$modal.find('.NB-mailbox-save').text(gettext('Save mailbox'));
    },

    toggle_pause: function (id) {
        var self = this;
        var mailbox = _.find(this.mailboxes, function (m) { return m.id === id; });
        if (!mailbox) return;
        $.ajax({
            url: '/newsletters/mailboxes/pause/', type: 'POST', dataType: 'json',
            headers: { 'X-CSRFToken': $.cookie('csrftoken') },
            data: { mailbox_id: id, paused: mailbox.paused ? '0' : '1' }
        }).done(function () {
            self.load_mailboxes();
        });
    },

    remove_mailbox: function (id) {
        var self = this;
        $.ajax({
            url: '/newsletters/mailboxes/remove/', type: 'POST', dataType: 'json',
            headers: { 'X-CSRFToken': $.cookie('csrftoken') },
            data: { mailbox_id: id }
        }).done(function () {
            self.load_mailboxes();
        });
    }

});
